#include "daisy_seed.h"
#include "../common/remote_flash.h"
#include "../common/clip_inbox.h"
#include "../common/chordformer.h"
#include "../common/frontend.h"
#include "../common/data_file.h"
#include "../common/decoder.h"
#include "../common/tiny_ram.h"

using namespace daisy;

// The 256 KB program: the memory of a clip planned the way MCUNet's TinyEngine and MCUNetV2 plan it, every
// number the same as firmware/chordformer computes (firmware/common/tiny_ram.h; tools/laptop/tiny_check.cpp
// checks it on the laptop).
// - The front end writes the frames read straight into the network's stream, as
//   LoadFeatures would leave them (frontend.h, FRONTEND_STREAM): no spectrogram array is kept.
// - Every stage's scratch comes from one arena sized for the model this build is made for
//   (TINY_ARENA_FLOATS in the Makefile), and attention goes a piece of the clip at a time
//   (RunModelIntoDecoder).
// - Each frame's scores go straight into the decoder, whose back pointers take 9 bits.
// It takes clips as audio, sent or recorded, of up to SMALL_RAM_SECONDS seconds, one run with 16-bit
// attention, for a model that reads every 4th frame or fewer at a pool of 4. The model is
// read in place from the QSPI flash.
//
// Nothing is kept in the SDRAM. The front end takes the clip's sound as it arrives, from the codec through
// the small ring, or from the laptop in pieces the program asks for ("need N samples", which tools/board/board_check.py
// answers). No sound is stored. heard, the codec's ring, holds the laptop's pieces while no recording runs.
#ifndef TINY_STEP
#define TINY_STEP 4 // the build holds the frames a model reading every TINY_STEP-th frame reads
#endif
#define TINY_TEXT_OF(x) #x
#define TINY_TEXT(x) TINY_TEXT_OF(x) // a number from the build's settings as text, for a message
const uint8_t *const kDataInFlash   = (const uint8_t *)DATA_ADDRESS;
const size_t         kMaxClipFrames = (size_t)(SMALL_RAM_SECONDS * 22050.0 / 512.0) + 1; // frames of sound in one clip
const size_t         kMaxFrames     = (kMaxClipFrames + TINY_STEP - 1) / TINY_STEP;     // the frames read
const size_t         kMaxKeys       = (kMaxFrames + 3) / 4;                             // attention keys, one for every 4 frames read
const size_t         kBackChords    = 304;                                              // the decoder's table holds 301 chords
const float          kFramesPerSecond = 22050.0f / 512.0f;

DaisySeed hw;
Model     model;
Frontend  frontend;
Resampler resampler;

// What the audio input has delivered and the main loop has not yet picked up, while a clip is recorded.
const size_t      kHeardRoom = 2048; // a power of two: 43 ms of the codec's audio
float             heard[kHeardRoom];
volatile uint32_t heard_in, heard_out;
volatile bool     heard_first_block;
const size_t      kSendPiece = 4000;
size_t            audio_frames;

float                 stream[kMaxFrames * kWidth];        // the network's stream: the front end writes the frames read into it
float                 arena_floats[TINY_ARENA_FLOATS];    // every stage's scratch
uint8_t               back_bits[(kMaxFrames * kBackChords * 9 + 7) / 8 + 4]; // the decoder's back pointers, 9 bits each
uint16_t              picks[kMaxFrames];
uint32_t              block_prints[kBlocks];

// The clip's sound that arrives from the laptop, in pieces: the USB interrupt writes it into the codec's ring, which
// no recording uses meanwhile.
const size_t      kUsbPiece = 1024; // samples asked for at once
volatile uint32_t usb_got, usb_want;
volatile bool     strict_clip;   // the laptop has asked for a clip to be streamed

// The FNV-1a fingerprint of the sound, taken a piece at a time (Fingerprint in int8_linear.h takes it whole).
uint32_t audio_print;
void AddToPrint(const void *data, size_t n)
{
    const uint8_t *p = (const uint8_t *)data;
    for(size_t i = 0; i < n; i++) audio_print = (audio_print ^ p[i]) * 16777619u;
}

// Prints a message forever. Used when the program cannot go on.
void GiveUp(const char *message)
{
    while(1)
    {
        hw.PrintLine(message);
        System::Delay(2000);
    }
}

// Takes one clip's sound from the laptop in pieces, straight into the front end. Returns false if a piece stopped
// arriving.
bool StreamFromLaptop(size_t frames, size_t step, bool exact)
{
    uint32_t work = 0;
    StartStreamClip(frontend, stream, frames, step, exact);
    audio_print = 2166136261u;
    for(size_t done = 0, total = frames * kHop; done < total;)
    {
        size_t n = total - done < kUsbPiece ? total - done : kUsbPiece;
        usb_got  = 0;
        usb_want = n * sizeof(int16_t);
        hw.PrintLine("need %d samples", (int)n);
        uint32_t asked = System::GetNow();
        while(usb_got < usb_want)
            if(System::GetNow() - asked > 3000)
            {
                hw.PrintLine("clip dropped: its bytes stopped arriving");
                usb_want = 0;
                return false;
            }
        usb_want = 0;
        uint32_t began = System::GetTick();
        AddToPrint((const void *)heard, n * sizeof(int16_t));
        PushAudio(frontend, (const int16_t *)heard, n);
        work += System::GetTick() - began;
        done += n;
    }
    uint32_t began = System::GetTick();
    FinishClip(frontend);
    work += System::GetTick() - began;
    float seconds = work / (float)System::GetTickFreq(), length = frames / kFramesPerSecond;
    hw.PrintLine("audio %08x", (unsigned)audio_print);
    hw.PrintLine("front end ran in " FLT_FMT3 " s for " FLT_FMT3 " s of audio: " FLT_FMT3 " times audio length",
                 FLT_VAR3(seconds), FLT_VAR3(length), FLT_VAR3(seconds / length));
    return true;
}

// As in firmware/chordformer: the audio interrupt sets the codec's samples aside while a clip is recorded.
void HearAudio(AudioHandle::InputBuffer in, AudioHandle::OutputBuffer out, size_t size)
{
    if(heard_first_block)
    {
        heard_first_block = false;
        for(size_t i = 0; i < size; i++) out[0][i] = out[1][i] = 0.0f;
        return;
    }
    for(size_t i = 0; i < size; i++)
    {
        heard[heard_in & (kHeardRoom - 1)] = 0.5f * (in[0][i] + in[1][i]);
        heard_in                           = heard_in + 1;
        out[0][i]                          = in[0][i];
        out[1][i]                          = in[1][i];
    }
}

// Records a clip from the audio input straight into the front end: each sample goes through the resampler and the
// front end while the codec's ring fills. The ring holds 43 ms, and the front end's longest burst is a few ms.
void RecordClip(size_t frames, size_t step, bool exact)
{
    StartResampler(resampler);
    heard_in = heard_out = 0;
    heard_first_block    = true;
    float    loudest = 0.0f;
    double   power = 0.0;
    size_t   kept = 0, samples = 0;
    uint32_t most_waiting = 0, lost = 0, start = System::GetNow();
    audio_print = 2166136261u;
    StartStreamClip(frontend, stream, frames, step, exact);
    hw.SetLed(true);
    hw.StartAudio(HearAudio);
    while(kept < frames * kHop)
    {
        while(heard_out != heard_in && kept < frames * kHop)
        {
            // The backlog is looked at before every sample: the front end's burst is inside this loop, so this is where it shows
            uint32_t waiting = heard_in - heard_out;
            if(waiting > most_waiting) most_waiting = waiting;
            if(waiting > kHeardRoom)
            {
                lost += waiting - kHeardRoom; // the codec has overwritten that many
                heard_out = heard_in - kHeardRoom;
            }
            float sample = heard[heard_out & (kHeardRoom - 1)], resampled;
            heard_out    = heard_out + 1;
            loudest      = fmaxf(loudest, fabsf(sample));
            power += (double)sample * sample;
            samples++;
            if(Resample(resampler, sample, &resampled))
            {
                int16_t one = Sample16(resampled);
                AddToPrint(&one, sizeof one);
                PushAudio(frontend, &one, 1);
                kept++;
            }
        }
    }
    hw.StopAudio();
    hw.SetLed(false);
    FinishClip(frontend);
    float recording = (System::GetNow() - start) / 1000.0f;
    hw.PrintLine("recorded %d frames in " FLT_FMT3 " s. Loudest sample " FLT_FMT3 " of 1. Most samples waiting %d of %d",
                 (int)frames, FLT_VAR3(recording), FLT_VAR3(loudest), (int)most_waiting, (int)kHeardRoom);
    hw.PrintLine("input rms " FLT_FMT(7) " loudest " FLT_FMT(7) " of 1 over %d samples, lost %d, peak of the spectrogram " FLT_FMT(6),
                 FLT_VAR(7, sqrtf((float)(power / samples))), FLT_VAR(7, loudest), (int)samples, (int)lost, FLT_VAR(6, frontend.peak));
    hw.PrintLine("audio %08x", (unsigned)audio_print);
}

// As in firmware/chordformer: how far each buffer and the stack reached since the last report, each
// buffer filled with a pattern that no arithmetic writes and the stack's room below it too.
const uint32_t kPaint    = 0x7FA5A5A5;
const uint32_t kStackTop = 0x20020000;
extern "C" uint8_t _edtcmram_bss;
struct Tracked
{
    const char *name;
    void       *at;
    size_t      bytes;
};
const Tracked kTracked[] = {{"network", stream, sizeof(stream)},   {"arena", arena_floats, sizeof(arena_floats)}, {"decoder", back_bits, sizeof(back_bits)}, {"chords", picks, sizeof(picks)},        {"heard", heard, sizeof(heard)}};

// Fills the words from `from` up to `to` with the pattern.
void Paint(uint32_t *from, uint32_t *to)
{
    while(from < to) *from++ = kPaint;
}

// The bytes of a buffer up to its last word that no longer holds the pattern.
size_t Reached(const void *at, size_t bytes)
{
    const uint32_t *words = (const uint32_t *)at;
    size_t          n     = bytes / 4;
    while(n > 0 && words[n - 1] == kPaint) n--;
    return n * 4;
}

// Prints how far each buffer and the stack reached since they were last filled with the pattern, as
// "memory <name> <bytes reached> of <bytes reserved>", then fills them again.
void ReportMemory(size_t model_bytes)
{
    hw.PrintLine("memory flash_model %d of %d", (int)model_bytes, (int)model_bytes); // read in place: flash, not RAM
    for(const Tracked &t : kTracked) hw.PrintLine("memory %s %d of %d", t.name, (int)Reached(t.at, t.bytes), (int)t.bytes);
    uint32_t *bottom = (uint32_t *)&_edtcmram_bss;
    uint32_t *below  = (uint32_t *)(__get_MSP() - 1024);
    uint32_t *lowest = bottom;
    while(lowest < below && *lowest == kPaint) lowest++;
    hw.PrintLine("memory stack %d of %d", (int)(kStackTop - (uint32_t)lowest), (int)(kStackTop - (uint32_t)bottom));
    for(const Tracked &t : kTracked) Paint((uint32_t *)t.at, (uint32_t *)((uint8_t *)t.at + t.bytes));
    Paint(bottom, below);
}

// Runs the network on the frames in the stream and the decoder on its scores, a frame at a time, then
// prints what firmware/chordformer prints: the times, the fingerprints at each stage and the chords as
// segments.
void RunAndDecode(const ChordTable &table, size_t read, size_t step, size_t pool, size_t clip_frames)
{
    Arena         arena = MakeArena(arena_floats, TINY_ARENA_FLOATS);
    StreamDecoder decoder;
    ScorePrints   score_prints;
    StageTicks    ms;
    StartDecoder(decoder, table, back_bits, kChangePenalty / step);
    RunModelIntoDecoder(arena, model, stream, read, pool, decoder, score_prints, System::GetNow, &ms, block_prints);
    if(arena.overflow)
    {
        hw.PrintLine("clip refused: the model needs more scratch than this build's %d floats", (int)TINY_ARENA_FLOATS);
        return;
    }
    float seconds = (ms.feed_forward + ms.convolution + ms.attention + ms.output) / 1000.0f, audio = clip_frames / kFramesPerSecond;
    hw.PrintLine("network ran in " FLT_FMT3 " s for " FLT_FMT3 " s of audio: " FLT_FMT3 " times audio length",
                 FLT_VAR3(seconds), FLT_VAR3(audio), FLT_VAR3(seconds / audio));
    hw.PrintLine("feed-forward %d ms  convolution %d ms  attention %d ms  output %d ms",
                 (int)ms.feed_forward, (int)ms.convolution, (int)ms.attention, (int)ms.output);
    uint32_t start = System::GetNow();
    FinishDecoder(decoder, picks);
    hw.PrintLine("decoder ran in %d ms", (int)(System::GetNow() - start)); // the rest of its work ran with the output layer
    hw.PrintLine("arena %d of %d floats", (int)arena.peak, (int)TINY_ARENA_FLOATS);
    hw.PrintLine("prints %08x %08x %08x %08x %08x %08x %08x", (unsigned)block_prints[0], (unsigned)block_prints[1], (unsigned)block_prints[2],
                 (unsigned)block_prints[3], (unsigned)score_prints.scores, (unsigned)score_prints.probabilities,
                 (unsigned)Fingerprint(picks, read * sizeof(uint16_t)));
    for(size_t first = 0; first < read; first = SegmentEnd(picks, read, first))
    {
        size_t end  = SegmentEnd(picks, read, first);
        float  from = first * step / kFramesPerSecond;
        float  to   = (end < read ? end * step : clip_frames) / kFramesPerSecond;
        hw.PrintLine("chord " FLT_FMT3 " " FLT_FMT3 " %s", FLT_VAR3(from), FLT_VAR3(to), table.chords[picks[first]].name);
    }
}

// Runs inside the USB interrupt for every packet from the laptop that is not the flash command. A clip of sound comes
// in pieces: after "tinychord:audio", a frame count and a pool, the laptop sends only what the program asks for.
// Everything else goes to ClipBytes (clip_inbox.h).
void StrictBytes(uint8_t *bytes, uint32_t *length)
{
    if(usb_want > 0)
    {
        size_t n = *length < usb_want - usb_got ? *length : usb_want - usb_got;
        memcpy((uint8_t *)heard + usb_got, bytes, n);
        usb_got = usb_got + n;
        return;
    }
    const size_t audio = sizeof(kAudioCommand) - 1;
    if(!inbox.ready && *length >= audio + 8 && memcmp(bytes, kAudioCommand, audio) == 0)
    {
        uint32_t frames, pool;
        memcpy(&frames, bytes + audio, 4);
        memcpy(&pool, bytes + audio + 4, 4);
        bool     whole  = (pool & kWholeAttention) != 0, compute_read = (pool & kComputeReadFrames) != 0;
        uint32_t shifts = (pool & (kFollowTuning - 1)) / kOneMoreShift + 1;
        bool     tuned  = (pool & kFollowTuning) != 0;
        pool &= kWholeAttention - 1;
        if(frames == 0 || frames > kMaxClipFrames || pool == 0 || shifts > kMaxShifts) return;
        inbox.frames = frames, inbox.pool = pool, inbox.whole = whole, inbox.shifts = shifts, inbox.tuned = tuned;
        inbox.compute_read = compute_read, inbox.is_audio = true, inbox.record = inbox.live = inbox.send_back = inbox.memory = inbox.bench = false;
        strict_clip = true;
        inbox.ready = true;
        return;
    }
    ClipBytes(bytes, length);
}

// Runs every clip the laptop sends as audio, or records one from the audio input when the laptop
// asks, and prints its chords.
int main(void)
{
    hw.Init(true);
    EnableRemoteFlash();
    ListenForClips(nullptr, nullptr, kMaxClipFrames); // clips come as audio, in pieces, or are recorded
    other_laptop_bytes = StrictBytes;
    hw.StartLog(true);

    // Step 1: find data.bin in the flash and read the model in place
    DataFile data;
    if(!OpenData(kDataInFlash, &data)) GiveUp("no data file in the flash. Delete firmware/chordformer/build/data.flashed, then tools/flash.sh chordformer_256k");
    size_t model_bytes = data.model_bytes;
    if(!LoadModel(data.model, &model)) GiveUp("the model is not the shape this code expects, or stores its floats in 16 bits, which this build has no room to widen");
    ChordTable table = LoadChords(data.chords);
    if(table.count > kBackChords) GiveUp("there are more chords than this program has room for");
    if(data.step < TINY_STEP) GiveUp("this build holds the frames of a model whose frame step is " TINY_TEXT(TINY_STEP) " or more");
    hw.PrintLine("clock %d Hz  model %d bytes read in place from the QSPI flash", (int)System::GetSysClkFreq(), (int)model_bytes);
    hw.PrintLine("256 KB program: clips of up to %d s, no sound kept, the front end writing into the network's stream, scratch %d floats", (int)SMALL_RAM_SECONDS,
                 (int)TINY_ARENA_FLOATS);
    if(data.step > 1) hw.PrintLine("the model reads every %d-th frame", (int)data.step);
    hw.PrintLine("test clip skipped: this build takes clips as audio only");
    hw.PrintLine("ready for clips of up to %d frames and %d attention keys, of which the model reads at most %d frames", (int)kMaxClipFrames, (int)kMaxKeys, (int)kMaxFrames);

    // Step 2: run each clip the laptop sends as audio, or asks to be recorded here
    while(1)
    {
        System::Delay(1);
        if(DropStalledClip()) hw.PrintLine("clip dropped: its bytes stopped arriving");
        if(!inbox.ready) continue;
        if(inbox.stop)
        {
            // Stop ends live chords, which this build does not have. Without this the loop would take the
            // message for a clip and run the last one again.
            hw.PrintLine("stop: live chords are not in the 256 KB program");
            hw.PrintLine("clip done");
            inbox.stop = inbox.ready = false;
            continue;
        }
        if(inbox.send_back)
        {
            hw.PrintLine("heard 0 samples");
            hw.PrintLine("the 256 KB program keeps no sound");
            hw.PrintLine("clip done");
            inbox.send_back = inbox.stop = inbox.ready = false;
            continue;
        }
        if(inbox.memory || inbox.bench)
        {
            if(inbox.memory) ReportMemory(model_bytes);
            if(inbox.bench) hw.PrintLine("bench: not in the 256 KB program");
            hw.PrintLine("clip done");
            inbox.memory = inbox.bench = inbox.stop = inbox.ready = false;
            continue;
        }
        size_t frames = inbox.frames, pool = inbox.pool, step = data.step;
        bool   exact  = !inbox.compute_read;
        hw.PrintLine(exact ? "front end keeps only the frames the model reads" : "front end computes only the frames the model reads");
        if(inbox.record)
            RecordClip(frames, step, exact);
        else if(!StreamFromLaptop(frames, step, exact))
        {
            hw.PrintLine("clip done");
            strict_clip = inbox.stop = inbox.ready = false;
            continue;
        }
        audio_frames = frames;
        hw.PrintLine("attention on 16-bit whole numbers");
        size_t read = FramesKept(frames, step); // the frames the model reads, in the stream
        hw.PrintLine("clip %d frames, pool %d, features in the stream %08x", (int)frames, (int)pool, (unsigned)Fingerprint(stream, read * kWidth * sizeof(float)));
        if(inbox.shifts > 1 || !inbox.whole || inbox.tuned)
            hw.PrintLine("clip refused: the 256 KB program runs one 16-bit attention run per clip, with no tuning");
        else if(read > kMaxFrames)
            hw.PrintLine("clip refused: the model reads %d of its frames and there is room for %d", (int)read, (int)kMaxFrames);
        else if(Keys(read, pool) > kMaxKeys)
            hw.PrintLine("clip refused: it needs %d attention keys and there is room for %d", (int)Keys(read, pool), (int)kMaxKeys);
        else
            RunAndDecode(table, read, step, pool, frames);
        hw.PrintLine("clip done");
        strict_clip = inbox.stop = inbox.ready = false; // a stop that came while the clip ran has nothing left to stop
    }
}
