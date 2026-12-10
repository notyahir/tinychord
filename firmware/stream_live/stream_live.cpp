// The streaming program. Live chords from the streaming model: every 92.9 ms a frame goes through the network and
// the chord shown is updated. Nothing but this program is written to the flash: the model comes over USB into the
// SDRAM and stays until the board is reset. README.md beside this file says how to build, flash and check it.
//
// Messages (the laptop's side: the app, tools/app/server.py, for the model and for live; tools/board/stream_check.py
// for sent audio):
//   "tinychord:data"   a streaming model's data.bin (models/stream_0.17_8bit). Its test clip runs one frame at a
//                      time, and the fingerprint of its scores is printed.
//   "tinychord:audio"  16-bit audio at 22,050 a second, run through the live chain as if it were heard: one line a
//                      chord change, then the scores' fingerprint, which must be the laptop's for the same samples
//                      (tools/laptop/stream_laptop.cpp), and the time a step took, all told and by part (front end,
//                      network, decoder).
//   "tinychord:live"   the audio input, without a stop: a line each time the chord shown changes, the Pod's
//                      lights showing it, and a line every second on how the board keeps up. "tinychord:stop"
//                      ends it, with the time of each part, the resampling and the audio interrupt too.
// Each answer ends with "clip done".
#include "daisy_seed.h"
#include "../common/remote_flash.h"
#include "../common/data_file.h"
#include "../common/chord_lights.h"
#include "../common/data_inbox.h"
#include "../common/live_frontend.h"
#include "../common/stream_net.h"

using namespace daisy;

DaisySeed  hw;
Model      model;
ChordTable table;
bool       have_model;

const size_t kKeys         = STREAM_KEYS; // past frames attention keeps: 54 is 5 s
const float  kSwitchCost   = SWITCH_COST; // what the decoder charges for changing chord (15: see the Makefile)
const size_t kModelFloats  = 128 * 1024;
const size_t kRows         = 19380;            // frames read a session can last: 30 minutes (live_frontend.h)
const size_t kAudioFrames  = 5 * 60 * 43;      // frames of audio a "tinychord:audio" message may carry: 5 minutes
const size_t kHeardRoom    = 8192;             // a power of two: 170 ms of the codec's audio

// Floats the stream keeps between steps (StreamFloats in stream_net.h: attention's keys and values, and the filters'
// past frames). The room below is enough for the streaming model with 54 keys (29,952 floats); a build for a wider
// model sets its own with -DSTREAM_MEMORY_FLOATS.
#ifndef STREAM_MEMORY_FLOATS
#define STREAM_MEMORY_FLOATS (2 * kStreamKeysMost * kWidth)
#endif

float DSY_SDRAM_BSS               model_floats[kModelFloats];
alignas(32) uint8_t DSY_SDRAM_BSS sent_data[4 * 1024 * 1024];
float DSY_SDRAM_BSS               rows[kRows * kCqtBins];
int16_t DSY_SDRAM_BSS             sent_audio[kAudioFrames * kHop];
float DSY_SDRAM_BSS               sent_features[8 * kCqtBins]; // ListenForClips wants somewhere for features; none are taken
float                             stream_memory[STREAM_MEMORY_FLOATS];
LiveFrontend                      live;
Stream                            stream;
LiveDecoder                       decoder;
Resampler                         resampler;

float             heard[kHeardRoom];
volatile uint32_t heard_in;
uint32_t          heard_out;
volatile bool     heard_first_block;
volatile uint64_t heard_ticks; // ticks the audio interrupt took, all told (written there only, read once audio stops)

// The Pod's two lights (as firmware/chordformer/chordformer.cpp): red, green and blue of LED 1, then LED 2.
const Pin   kLightPins[6] = {seed::D20, seed::D19, seed::D18, seed::D17, seed::D24, seed::D23};
GPIO        light_pins[6];
ChordLights lights;
uint32_t    light_ms;

void ShowLights()
{
    const Light   one = lights.root, two = TriadLightAt(lights, light_ms);
    const uint8_t levels[6] = {one.red, one.green, one.blue, two.red, two.green, two.blue};
    const uint8_t turn      = light_ms % kLightFull;
    for(size_t i = 0; i < 6; i++) light_pins[i].Write(levels[i] <= turn);
    light_ms++;
}

void LightsOff()
{
    lights = ChordLights{};
    for(GPIO &pin : light_pins) pin.Write(true);
}

// The audio interrupt while live: the lights, then the codec's samples set aside (left and right averaged) and
// passed on to the output. The codec's first block is left out (see firmware/chordformer).
void HearLive(AudioHandle::InputBuffer in, AudioHandle::OutputBuffer out, size_t size)
{
    const uint32_t begin = System::GetTick();
    ShowLights();
    if(heard_first_block)
    {
        heard_first_block = false;
        for(size_t i = 0; i < size; i++) out[0][i] = out[1][i] = 0.0f;
    }
    else
        for(size_t i = 0; i < size; i++)
        {
            heard[heard_in & (kHeardRoom - 1)] = 0.5f * (in[0][i] + in[1][i]);
            heard_in                           = heard_in + 1;
            out[0][i]                          = in[0][i];
            out[1][i]                          = in[1][i];
        }
    heard_ticks = heard_ticks + (System::GetTick() - begin);
}

uint32_t Fnv(const void *bytes, size_t n, uint32_t h)
{
    const uint8_t *p = (const uint8_t *)bytes;
    for(size_t i = 0; i < n; i++) h = (h ^ p[i]) * 16777619u;
    return h;
}

// What one run of the chain keeps track of.
struct Run
{
    size_t   steps;
    size_t   shown; // the chord on show, kMaxChords before the first
    uint32_t print; // fingerprint of every step's scores
    uint32_t longest; // ticks the longest step took: front end excluded, network and decoder included
    uint64_t total;   // and all of them: 64 bits, as 32 wrap after 18 s of steps
    // Ticks by part, all told: the front end over every sample (most samples only fill its rows; a few finish a
    // frame), its longest single sample, the network, the decoder, and while live the resampling from the codec's
    // rate. The audio interrupt is heard_ticks.
    uint64_t frontend, network, decoder, resampling;
    uint32_t frontend_longest;
};

void StartRun(Run &r)
{
    StartLive(live, rows, kRows);
    StartStream(&stream, model, kKeys, stream_memory);
    StartDecoder(decoder);
    r       = Run{};
    r.shown = kMaxChords;
    r.print = 2166136261u;
}

// Takes one 16-bit sample. When a step is due, runs it, and prints and shows the chord if it changed.
// `seconds` is the time of the sample, from the start of the run.
void TakeSample(Run &r, int16_t sample, bool show)
{
    float          features[kBins], scores[kScores];
    const uint32_t before = System::GetTick();
    const bool     due    = PushLive(live, sample, features);
    uint32_t       start  = System::GetTick();
    r.frontend += start - before;
    r.frontend_longest = start - before > r.frontend_longest ? start - before : r.frontend_longest;
    if(!due) return;
    StepStream(&stream, features, scores);
    const uint32_t networked = System::GetTick();
    r.print                  = Fnv(scores, sizeof(scores), r.print);
    const uint32_t decoding  = System::GetTick();
    size_t         shown     = StepDecoder(decoder, table, scores, kSwitchCost);
    uint32_t       took      = System::GetTick() - start;
    r.network += networked - start;
    r.decoder += start + took - decoding;
    r.total += took;
    r.longest = took > r.longest ? took : r.longest;
    r.steps++;
    if(shown == r.shown) return;
    r.shown = shown;
    if(show) lights = LightsOf(table.chords[shown]);
    hw.PrintLine("chord " FLT_FMT3 " %s", FLT_VAR3((float)live.samples / kAudioRate), table.chords[shown].name);
}

void PrintRun(const Run &r)
{
    const float us = 1e6f / (float)System::GetTickFreq();
    hw.PrintLine("stream %d steps, fingerprint %08x", (int)r.steps, (unsigned)r.print);
    hw.PrintLine("step: mean %d us, longest %d us", (int)(r.steps ? (float)r.total * us / r.steps : 0), (int)(r.longest * us));
    const float per = r.steps ? us / r.steps : 0.0f; // from ticks all told to microseconds a step
    hw.PrintLine("parts a step, us: front end " FLT_FMT(1) ", network " FLT_FMT(1) ", decoder " FLT_FMT(1), FLT_VAR(1, r.frontend * per),
                 FLT_VAR(1, r.network * per), FLT_VAR(1, r.decoder * per));
    hw.PrintLine("front end, longest sample: " FLT_FMT(1) " us", FLT_VAR(1, r.frontend_longest * us));
}

// The model that came over USB: checked, loaded, and its test clip run one frame at a time. Null, or why not.
const char *LoadSent()
{
    const size_t count = data_inbox.count;
    if(count == 0 || count > sizeof(sent_data)) return "there is no room for a file of that many bytes";
    if(Adler32(sent_data, count) != data_inbox.sum) return "its bytes did not arrive unchanged";
    DataFile data;
    if(!OpenData(sent_data, &data)) return "it is not a data file";
    if(!LoadModel(data.model, &model, model_floats, kModelFloats)) return "the model is not the shape this code expects";
    if(StreamFloats(model, kKeys) > sizeof(stream_memory) / sizeof(float)) return "the stream needs more memory than set aside";
    table = LoadChords(data.chords);
    uint32_t frames;
    memcpy(&frames, data.clip, 4);
    const float *features = (const float *)(data.clip + 4 + 24);
    float        scores[kScores];
    uint32_t     print = 2166136261u;
    StartStream(&stream, model, kKeys, stream_memory);
    for(size_t t = 0; t < frames; t++)
    {
        StepStream(&stream, features + t * kBins, scores);
        print = Fnv(scores, sizeof(scores), print);
    }
    hw.PrintLine("model %d bytes, adler32 %08x", (int)data.model_bytes, (unsigned)Adler32(data.model, data.model_bytes));
    hw.PrintLine("test clip %d frames, fingerprint %08x", (int)frames, (unsigned)print);
    return nullptr;
}

// Live chords from the audio input until the laptop says stop.
void RunLive()
{
    Run r;
    StartRun(r);
    StartResampler(resampler);
    heard_in = heard_out = 0;
    heard_first_block    = true;
    heard_ticks          = 0;
    light_ms             = 0;
    uint32_t most_waiting = 0, lost = 0, last_report = System::GetNow(), began = System::GetNow();
    float    loudest = 0.0f; // the loudest sample since the last report, of full scale
    hw.StartAudio(HearLive);
    hw.PrintLine("live started: a step every 92.9 ms, %d keys, switch cost " FLT_FMT(1), (int)kKeys, FLT_VAR(1, kSwitchCost));
    while(!inbox.stop && live.next < kRows)
    {
        uint32_t waiting = heard_in - heard_out;
        if(waiting > kHeardRoom)
        {
            lost += waiting - kHeardRoom; // the ring was overrun: those samples are gone
            heard_out = heard_in - kHeardRoom;
        }
        most_waiting = waiting > most_waiting ? waiting : most_waiting;
        while(heard_out != heard_in)
        {
            float sample = heard[heard_out & (kHeardRoom - 1)], resampled;
            heard_out    = heard_out + 1;
            loudest      = fmaxf(loudest, fabsf(sample));
            const uint32_t before = System::GetTick();
            const bool     got    = Resample(resampler, sample, &resampled);
            r.resampling += System::GetTick() - before;
            if(got) TakeSample(r, Sample16(resampled), true);
        }
        // Once a second: the time heard (seconds of audio, as the chord lines give it), the steps so far, the
        // loudest sample since the last line, and whether the board keeps up. tools/app/server.py reads these.
        if(System::GetNow() - last_report >= 1000)
        {
            last_report = System::GetNow();
            hw.PrintLine("live " FLT_FMT3 " s: %d steps, loudest " FLT_FMT(4) ", waiting %d of %d, lost %d", FLT_VAR3((float)live.samples / kAudioRate), (int)r.steps,
                         FLT_VAR(4, loudest), (int)most_waiting, (int)kHeardRoom, (int)lost);
            most_waiting = 0;
            loudest      = 0.0f;
        }
    }
    hw.StopAudio();
    LightsOff();
    const uint32_t wall = System::GetNow() - began;
    PrintRun(r);
    // While live, also the resampling and the audio interrupt, and the share of the chip all parts kept busy.
    const float us  = 1e6f / (float)System::GetTickFreq();
    const float per = r.steps ? us / r.steps : 0.0f;
    hw.PrintLine("live parts a step, us: resampling " FLT_FMT(1) ", audio interrupt " FLT_FMT(1), FLT_VAR(1, r.resampling * per),
                 FLT_VAR(1, heard_ticks * per));
    const float busy = (float)(r.frontend + r.network + r.decoder + r.resampling + heard_ticks) * us / 1000.0f;
    hw.PrintLine("live busy " FLT_FMT(1) " ms of %d ms", FLT_VAR(1, busy), (int)wall);
    hw.PrintLine("live stopped after %d steps, %d samples lost", (int)r.steps, (int)lost);
}

int main(void)
{
    hw.Init(true); // 480 MHz
    EnableRemoteFlash();
    ListenForClips(sent_features, sent_audio, kAudioFrames, 8);
    ListenForData(sent_data, sizeof(sent_data));
    inbox.takes_live = true;
    for(size_t i = 0; i < 6; i++) light_pins[i].Init(kLightPins[i], GPIO::Mode::OUTPUT);
    LightsOff();
    hw.StartLog(true);
    System::Delay(500);
    hw.PrintLine("stream live: send a streaming model (tinychord:data), then audio or live (%d keys)", (int)kKeys);
    while(1)
    {
        System::Delay(1);
        if(DropStalledData()) hw.PrintLine("data dropped after %d of %d bytes", (int)data_inbox.received, (int)data_inbox.count);
        if(DropStalledClip()) hw.PrintLine("clip dropped: its bytes stopped arriving");
        if(!inbox.ready) continue;
        if(data_inbox.arrived)
        {
            const char *why = LoadSent();
            have_model      = why == nullptr;
            if(why)
                hw.PrintLine("data refused: %s (%d bytes)", why, (int)data_inbox.count);
            else
                hw.PrintLine("data done");
        }
        else if(!have_model)
            hw.PrintLine("clip refused: no model yet (send one with tinychord:data)");
        else if(inbox.live)
            RunLive();
        else if(inbox.stop)
            hw.PrintLine("nothing to stop"); // a stop that came while nothing ran must not run the last clip again
        else if(inbox.is_audio && !inbox.record)
        {
            Run r;
            StartRun(r);
            for(size_t i = 0; i < inbox.frames * kHop; i++) TakeSample(r, sent_audio[i], false);
            PrintRun(r);
        }
        else
            hw.PrintLine("clip refused: this program takes a model, audio, live and stop");
        hw.PrintLine("clip done");
        data_inbox.arrived = data_inbox.fft = inbox.ready = inbox.live = inbox.stop = inbox.is_audio = inbox.record = false;
    }
}
