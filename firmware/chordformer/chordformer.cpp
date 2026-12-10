// The main program for the Daisy Pod. It checks itself against PyTorch once, then runs every clip the laptop sends,
// as a spectrogram or as sound, records one from the audio input when asked, or names live chords window after
// window, with the chord sounding now on the Pod's two lights and its screen. With no computer on the USB socket it
// starts live chords by itself. In live chords the Pod's two knobs set the decoder. README.md beside this file says
// what each message does; main() is at the end.
#include "daisy_seed.h"
#include "usbd_def.h"
#include "usbd_cdc_if.h"
#include "../common/remote_flash.h"
#include "../common/clip_inbox.h"
#include "../common/chordformer.h"
#include "../common/frontend.h"
#include "../common/data_file.h"
#include "../common/decoder.h"
#include "../common/compare.h"
#include "../common/layer_bench.h"
#include "../common/chord_lights.h"
#include "../common/chord_knobs.h"
#include "../common/screen_i2c.h"

using namespace daisy;

// The model file (the model, the decoder's chord table and a test clip) sits at its own
// address in the QSPI flash. The Makefile sets the address and says which file is sent there.
const uint8_t *const kDataInFlash = (const uint8_t *)DATA_ADDRESS;

const size_t kMaxFrames       = 3456; // frames read at once: 80 seconds of audio for a model that reads every frame
const size_t kMaxClipFrames   = 4 * kMaxFrames; // frames of sound in one clip: 320 seconds, which a model that reads every 4th frame can take whole
const size_t kMaxKeys         = 1024; // attention keys: at a pool of 1, 23.8 s of sound if every frame is read, 95 s if every 4th is
const size_t kModelRoom       = 7 * 1024 * 1024;
const size_t kBackChords      = kMaxChords;
const float  kFramesPerSecond = 22050.0f / 512.0f;

// The board, with one change: nothing is printed while it names chords by itself (`silent`).
// A printed line waits until a program on the laptop takes it, and with none there the
// program would stand still.
bool silent = false;
struct Board : DaisySeed
{
    template <typename... VA>
    static void PrintLine(const char *format, VA... va)
    {
        if(!silent) DaisySeed::PrintLine(format, va...);
    }
};
Board hw;
Model     model;
Frontend  frontend;
Resampler resampler;

// What the audio input has delivered and the main loop has not yet picked up. The
// codec hands over 48 samples at a time, a thousand times a second, inside an
// interrupt, which only sets them aside here.
const size_t      kHeardRoom = 8192; // a power of two: 170 ms of the codec's audio
float             heard[kHeardRoom];
volatile uint32_t heard_in, heard_out; // samples put in and taken out so far
volatile bool     heard_first_block;   // the codec's next block is its first since it was started
const size_t      kSendPiece = 4000;   // bytes handed to the USB port at a time. Not a multiple of 64, so every piece ends in a short packet
size_t            audio_frames;        // frames of audio in sent_audio: the last clip that came as audio or was recorded

// Reading weights straight from the QSPI flash is slow, so the whole model is
// copied into the SDRAM once. The large scratch memory, the results and the clip
// the laptop sends, as a spectrogram or as audio, live there too. The small scratch
// memory that attention rereads for every frame stays in on-chip memory, which
// is faster. It grows with the number of attention keys, which is why that number
// has its own limit.
alignas(32) uint8_t DSY_SDRAM_BSS model_ram[kModelRoom];
// A "TCH" model stores its floats in 16 bits; they are widened back to 32 here as it
// loads (LoadModel). The full-width models have about 84,000.
const size_t                      kModelFloats = 128 * 1024;
float DSY_SDRAM_BSS               model_floats[kModelFloats];
float DSY_SDRAM_BSS               large[LargeFloats(kMaxFrames)];
float                             fast[FastFloats(kMaxKeys)];
float DSY_SDRAM_BSS               sent_features[kMaxClipFrames * kCqtBins]; // all 288 bins of every frame of the clip
int16_t DSY_SDRAM_BSS             sent_audio[kMaxClipFrames * kHop];
float DSY_SDRAM_BSS               scores[kMaxFrames * kScores];
float DSY_SDRAM_BSS               summed[kMaxFrames * kScores]; // several runs' probabilities added up, when shifts are averaged
uint16_t DSY_SDRAM_BSS            back[kMaxFrames * kBackChords];
uint16_t DSY_SDRAM_BSS            picks[kMaxFrames];
uint32_t                          block_prints[kBlocks]; // fingerprints of the stream after each block of the last run
uint32_t                          model_sum;             // the Adler-32 checksum of the model's bytes, worked out once at the start

// Live chords (tinychord:live). The codec's sound is set aside without a stop, and the
// main loop, again and again, names the chords of the last window of it. A window
// takes seconds to work out, so what the codec delivers meanwhile waits in live_heard:
// 10.9 s of its 48,000 samples a second. From there it goes through the resampler into
// live_ring, the last 23.8 s of sound at 22,050 samples a second, which a window is cut from.
const size_t          kLiveHeardRoom = 1 << 19; // a power of two
const size_t          kLiveRoom      = 1 << 19; // a power of two
const size_t          kLiveLeast     = 86;      // frames before the first answer: 2 s
// A live window whose loudest value in the front end is below this is called silent and
// is not run: the board works while it listens here, and its own work reaches the input
// as a hum that the network would name as a chord (see RunLive).
const float           kLiveQuiet     = LIVE_QUIET;
// Live chords the board starts by itself when no computer is on its USB socket: the app's
// settings for a Daisy Pod. Windows of 5 s, one attention key for every 4 frames read,
// attention on 16-bit whole numbers, and a front end that computes only the frames the model reads.
const size_t          kOwnWindow     = 215;     // frames: 5 s
const size_t          kOwnPool       = 4;
const uint32_t        kUsbPatience   = 3000;    // ms a computer gets to set the USB port up
const uint32_t        kAlonePatience = 5000;    // ms with no program on the laptop before the board names chords by itself
float DSY_SDRAM_BSS   live_heard[kLiveHeardRoom];
int16_t DSY_SDRAM_BSS live_ring[kLiveRoom];
volatile uint32_t     live_in;      // samples the codec has delivered
uint32_t              live_out;     // and how many of them the resampler has taken
uint32_t              live_count;   // samples at 22,050 a second since live chords began
float                 live_loudest; // the loudest sample since the last window

// The Pod's screen, if it has one: firmware/common/chord_screen.h says what it shows and
// screen_i2c.h sends it. On a Pod with no screen none of this does anything. Where a
// stage prints how long it ran, the screen is drawn before or after it, not inside.
Screen     screen;
ScreenWire screen_wire;
char       screen_top[kScreenText] = "TinyChord"; // the top line: the model, once its file is found

// Shows a word for what the board is doing, and a detail in the bottom line.
void ShowState(const char *word, const char *detail)
{
    if(!screen_wire.there) return;
    DrawScreen(screen, screen_top, word, Font_11x18, detail);
    ShowScreen(screen_wire, screen);
}

// Shows a chord in large letters, over the same detail. "No chord" is written smaller, as the words are.
void ShowChord(const Chord &chord, const char *detail)
{
    if(!screen_wire.there) return;
    char name[kScreenText];
    WriteChordName(chord.name, name);
    DrawScreen(screen, screen_top, name, strcmp(chord.name, "N") == 0 ? Font_11x18 : Font_16x26, detail);
    ShowScreen(screen_wire, screen);
}

// Whether a computer is on the USB socket. A computer sets the port up within a second of
// the program's start; a charger or a battery never does. Looks for up to `patience_ms`.
extern "C" USBD_HandleTypeDef hUsbDeviceFS; // libDaisy's own record of the USB port
bool ComputerOnUsb(uint32_t patience_ms)
{
    for(uint32_t start = System::GetNow(); System::GetNow() - start < patience_ms; System::Delay(10))
        if(hUsbDeviceFS.dev_state == USBD_STATE_CONFIGURED) return true;
    return false;
}

// Makes every printed line wait until a program on the laptop has taken it, as
// StartLog(true) does, on a USB port that is already started.
struct LaptopLog : Logger<LOGGER_INTERNAL>
{
    static void WaitForReader() { pc_sync_ = LOGGER_SYNC_IN; }
};

// Whether a program on the laptop has the board's port open. A computer raises the port's
// DTR line when a program opens it and drops it when the program closes it, and tells the
// board each time. libDaisy ignores that message, so this takes it first and passes it on.
// `reader_seen`: one has had it open since the program started.
volatile bool reader_there = false, reader_seen = false;
int8_t (*plain_control)(uint8_t, uint8_t *, uint16_t);
int8_t WatchControl(uint8_t command, uint8_t *bytes, uint16_t length)
{
    if(command == CDC_SET_CONTROL_LINE_STATE)
    {
        reader_there = ((USBD_SetupReqTypedef *)bytes)->wValue & 1; // bit 0 is DTR
        if(reader_there) reader_seen = true;
    }
    return plain_control(command, bytes, length);
}
void WatchForReader()
{
    plain_control                  = USBD_Interface_fops_FS.Control;
    USBD_Interface_fops_FS.Control = WatchControl;
}

// Whether the laptop is there for the board: a program has the port open, or a message has
// come from one.
bool LaptopAsks()
{
    return reader_there || inbox.ready;
}

// Waits up to `patience_ms` for that.
bool LaptopWithin(uint32_t patience_ms)
{
    for(uint32_t start = System::GetNow(); System::GetNow() - start < patience_ms; System::Delay(10))
        if(LaptopAsks()) return true;
    return false;
}

// Prints a message forever. Used when the program cannot go on.
void GiveUp(const char *message)
{
    silent = false;
    ShowState("Stopped", "see the laptop");
    while(1)
    {
        hw.PrintLine(message);
        System::Delay(2000);
    }
}

// Computes a clip's spectrogram from its audio, leaving it in sent_features, and
// prints how long that took. The audio's fingerprint lets the laptop see that it
// arrived unchanged. With a step above 1 only every step-th frame is kept, one
// after another, and exact has every frame computed all the same, so that the
// clip's loudest value and every number kept are the usual ones.
void RunFrontend(const int16_t *audio, size_t frames, size_t step, bool exact)
{
    uint32_t start = System::GetNow();
    StartClip(frontend, sent_features, frames, step, step > 1, exact);
    PushAudio(frontend, audio, frames * kHop);
    FinishClip(frontend);
    float seconds = (System::GetNow() - start) / 1000.0f;
    float length  = frames / kFramesPerSecond;
    hw.PrintLine("audio %08x", (unsigned)Fingerprint(audio, frames * kHop * sizeof(int16_t)));
    hw.PrintLine("front end ran in " FLT_FMT3 " s for " FLT_FMT3 " s of audio: " FLT_FMT3 " times audio length",
                 FLT_VAR3(seconds), FLT_VAR3(length), FLT_VAR3(seconds / length));
}

// Runs inside the audio interrupt while a clip is being recorded: sets the new
// samples aside, left and right averaged, and passes the sound on to the output
// so that headphones on the Pod hear what it hears. The first block after the
// codec starts is left out: it is not sound. It holds one stale sample, as large
// as a quarter of full scale after a reset, and then zeros, which the front end
// would take for a click.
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

// Records a clip from the audio input, with the LED on, into sent_audio: 16-bit
// samples at 22,050 a second, as RunFrontend takes them. The spectrogram is left
// for after the recording, because the board hears its own work: with the front
// end running while the sound arrives, the noise in a silent recording is 9.5 dB
// higher. Prints how long the recording took, how loud the input got, and whether
// samples were lost.
void RecordClip(size_t frames)
{
    StartResampler(resampler);
    heard_in = heard_out = 0;
    heard_first_block    = true;
    float    loudest = 0.0f;
    size_t   kept = 0;
    uint32_t most_waiting = 0, start = System::GetNow();
    hw.SetLed(true);
    hw.StartAudio(HearAudio);
    while(kept < frames * kHop)
    {
        if(heard_in - heard_out > most_waiting) most_waiting = heard_in - heard_out;
        while(heard_out != heard_in && kept < frames * kHop)
        {
            float sample = heard[heard_out & (kHeardRoom - 1)], resampled;
            heard_out    = heard_out + 1;
            loudest      = fmaxf(loudest, fabsf(sample));
            if(Resample(resampler, sample, &resampled)) sent_audio[kept++] = Sample16(resampled);
        }
    }
    hw.StopAudio();
    hw.SetLed(false);
    float recording = (System::GetNow() - start) / 1000.0f;
    hw.PrintLine("recorded %d frames in " FLT_FMT3 " s. Loudest sample " FLT_FMT3 " of 1. Most samples waiting %d of %d",
                 (int)frames, FLT_VAR3(recording), FLT_VAR3(loudest), (int)most_waiting, (int)kHeardRoom);
}

// Sends the audio in sent_audio back to the laptop: a line that says how many
// samples, then the samples as raw bytes. The USB port takes one piece at a time
// and refuses the next until that one is gone, so each piece is offered until it
// is taken.
void SendAudioBack()
{
    hw.PrintLine("heard %d samples", (int)(audio_frames * kHop));
    UsbHandle      usb;
    uint8_t *const bytes = (uint8_t *)sent_audio;
    const size_t   count = audio_frames * kHop * sizeof(int16_t);
    for(size_t sent = 0; sent < count;)
    {
        size_t take = count - sent < kSendPiece ? count - sent : kSendPiece;
        while(usb.TransmitInternal(bytes + sent, take) != UsbHandle::Result::OK) {}
        sent += take;
    }
}

// How far each buffer and the stack really reach. The buffers are reserved for the
// longest clip and the largest model, so their size says little about what one clip
// of one model needs. Each is filled with a pattern no arithmetic writes, a NaN with
// a payload, and the highest word that no longer holds it says how far the clips
// since reached. The stack grows down from the top of the DTCM, and the lowest word
// below it that changed says how deep it went, interrupts included. The model is not
// filled: it is copied in once and its size is known.
const uint32_t kPaint    = 0x7FA5A5A5;
const uint32_t kStackTop = 0x20020000;  // _estack in libDaisy's linker script: the top of the DTCM
extern "C" uint8_t _edtcmram_bss;       // the bottom of the stack's room: the end of what the DTCM holds besides it
struct Tracked
{
    const char *name;
    void       *at;
    size_t      bytes;
};
const Tracked kTracked[] = {{"network", large, sizeof(large)},       {"attention", fast, sizeof(fast)},  {"features", sent_features, sizeof(sent_features)},
                            {"audio", sent_audio, sizeof(sent_audio)}, {"scores", scores, sizeof(scores)}, {"summed", summed, sizeof(summed)},
                            {"decoder", back, sizeof(back)},           {"chords", picks, sizeof(picks)},   {"heard", heard, sizeof(heard)}};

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

// Prints how far each buffer and the stack reached since they were last filled with
// the pattern, as "memory <name> <bytes reached> of <bytes reserved>", then fills
// them again. The first report after a start means nothing: nothing was filled yet.
// Before those lines, "model adler32 <checksum>": which model this is, since the
// number of bytes alone does not say (data_file.h, Adler32).
void ReportMemory(size_t model_bytes)
{
    hw.PrintLine("model adler32 %08x", (unsigned)model_sum);
    hw.PrintLine("memory model %d of %d", (int)model_bytes, (int)kModelRoom);
    hw.PrintLine("memory widened %d of %d", (int)(model.widened * sizeof(float)), (int)sizeof(model_floats));
    for(const Tracked &t : kTracked) hw.PrintLine("memory %s %d of %d", t.name, (int)Reached(t.at, t.bytes), (int)t.bytes);
    uint32_t *bottom = (uint32_t *)&_edtcmram_bss;
    uint32_t *below  = (uint32_t *)(__get_MSP() - 1024); // where the stack stands now, less 1 KB for this function's own calls
    uint32_t *lowest = bottom;
    while(lowest < below && *lowest == kPaint) lowest++;
    hw.PrintLine("memory stack %d of %d", (int)(kStackTop - (uint32_t)lowest), (int)(kStackTop - (uint32_t)bottom));
    for(const Tracked &t : kTracked) Paint((uint32_t *)t.at, (uint32_t *)((uint8_t *)t.at + t.bytes));
    Paint(bottom, below);
}

// Where the multiply's time goes. Times a layer's multiply, ApplyLinear on four
// frames, with the same weights in four places: read in place from the QSPI flash,
// where the model file sits; in the SDRAM, where the network keeps them; in the AXI
// SRAM, on-chip and cached like the SDRAM; and in the DTCM, which needs no
// cache and never waits. The numbers come out the same each way (the fingerprints
// say so), so the time that goes away is time spent waiting on memory. A layer is
// cut to the rows that fit in 64 KB: still four times the data cache, so the weights
// stream from memory on every pass, as in the network. While no clip runs,
// attention's scratch memory (`fast`, in the AXI SRAM) and the bottom of the stack's
// room in the DTCM are free to hold the copies.
float bench_in[kGroup * kMaxCols], bench_out[kGroup * kHidden];
static_assert(sizeof(fast) >= kBenchBytes, "attention's scratch memory holds a layer's cut");

// Microseconds for one pass of four frames through the layer, the average of
// kBenchPasses after one pass that is not counted. Leaves the output's fingerprint in *print.
float TimeLayer(const Linear &layer, uint32_t *print)
{
    ApplyLinear(layer, bench_in, bench_out);
    uint32_t start = System::GetTick();
    for(size_t i = 0; i < kBenchPasses; i++) ApplyLinear(layer, bench_in, bench_out);
    float us = (float)(System::GetTick() - start) * (1e6f / (float)System::GetTickFreq()) / kBenchPasses;
    *print   = Fingerprint(bench_out, kGroup * layer.rows * sizeof(float));
    return us;
}

// Times one layer in the four places and prints a line for it: "bench <name> rows <r>
// cols <c> packed <0 or 1> us <QSPI> <SDRAM> <SRAM> <DTCM> prints <four fingerprints>".
// flash_model is where the model sits in the QSPI flash, model_ram its copy in the SDRAM.
void BenchLayer(const char *name, const Linear &layer, const uint8_t *flash_model)
{
    // A low-rank pair is two matrices in two places, and the copies below move one.
    if(layer.rank)
    {
        hw.PrintLine("bench %s skipped: a low-rank pair", name);
        return;
    }
    Linear cut   = CutOf(layer);
    size_t bytes = cut.rows * RowBytes(cut, cut.cols);

    // The stack grows down from the top of the DTCM. The copy goes at the bottom,
    // and this needs the stack to stand well above it.
    int8_t *dtcm = (int8_t *)&_edtcmram_bss;
    if(__get_MSP() < (uint32_t)dtcm + bytes + 16 * 1024)
    {
        hw.PrintLine("bench %s skipped: the stack leaves no room in the DTCM", name);
        return;
    }
    const int8_t *places[4] = {(const int8_t *)flash_model + ((const uint8_t *)layer.w - model_ram), layer.w, (const int8_t *)fast, dtcm};
    memcpy(fast, layer.w, bytes);
    memcpy(dtcm, layer.w, bytes);
    uint32_t prints[4];
    float    us[4];
    for(size_t i = 0; i < 4; i++)
    {
        cut.w = places[i];
        us[i] = TimeLayer(cut, &prints[i]);
    }
    Paint((uint32_t *)fast, (uint32_t *)((uint8_t *)fast + bytes)); // as ReportMemory left them, so its next readings hold
    Paint((uint32_t *)dtcm, (uint32_t *)(dtcm + bytes));
    // One decimal: libDaisy's logger cuts a line past 125 characters, and with three
    // decimals a layer whose four times all reach four digits makes 126.
    hw.PrintLine("bench %s rows %d cols %d packed %d us " FLT_FMT(1) " " FLT_FMT(1) " " FLT_FMT(1) " " FLT_FMT(1) " prints %08x %08x %08x %08x", name,
                 (int)cut.rows, (int)cut.cols, (int)cut.packed, FLT_VAR(1, us[0]), FLT_VAR(1, us[1]), FLT_VAR(1, us[2]), FLT_VAR(1, us[3]),
                 (unsigned)prints[0], (unsigned)prints[1], (unsigned)prints[2], (unsigned)prints[3]);
}

// Times the first block's layers of each shape the network has, and the output
// layer, on an input that is the same every time.
void BenchLayers(const uint8_t *flash_model)
{
    FillBenchInput(bench_in, kGroup * kMaxCols);
    hw.PrintLine("bench clock %d Hz, %d passes of %d frames each", (int)System::GetSysClkFreq(), (int)kBenchPasses, (int)kGroup);
    for(size_t i = 0; i < kBenchLayers; i++) BenchLayer(kBenchNames[i], BenchLayerOf(model, i), flash_model);
}

// Keeps every step-th frame of the spectrogram, moved up to the front, for a model
// that reads only those. Returns how many frames are left.
size_t KeepEveryNth(float *features, size_t frames, size_t step)
{
    size_t kept = (frames + step - 1) / step;
    for(size_t j = 1; j < kept && step > 1; j++) memcpy(features + j * kCqtBins, features + j * step * kCqtBins, kCqtBins * sizeof(float));
    return kept;
}

// Runs the network on the frames the model reads of a clip, leaving its scores in
// `scores`, and prints how long it took in all and for each kind of stage, against
// the clip's length as sound. features points at the first bin the model reads in
// the first frame, and the frames lie `stride` floats apart. With several shifts
// the network runs once for each, starting 3 bins higher or lower for every
// semitone, and the runs' probabilities, turned back, add up in `summed`. A caller
// that follows the clip's tuning passes features that start a bin higher or lower. The
// clock counts milliseconds: the finer tick counter starts over every 18 seconds,
// and one stage can take longer.
void RunNetwork(const float *features, size_t stride, size_t frames, size_t pool, bool whole, size_t shifts, const uint32_t *head_sizes, float audio)
{
    StageTicks ms;
    if(shifts > 1) memset(summed, 0, frames * kScores * sizeof(float));
    for(size_t run = 0; run < shifts; run++)
    {
        RunModel(model, features + (int)kBinsToSemitone * ShiftOf(run), frames, scores, large, fast, pool, System::GetNow, &ms, block_prints, whole, stride);
        if(shifts > 1) AddTurnedBack(scores, frames, head_sizes, ShiftOf(run), summed);
    }
    float seconds = (ms.feed_forward + ms.convolution + ms.attention + ms.output) / 1000.0f;
    hw.PrintLine("network ran in " FLT_FMT3 " s for " FLT_FMT3 " s of audio: " FLT_FMT3 " times audio length",
                 FLT_VAR3(seconds), FLT_VAR3(audio), FLT_VAR3(seconds / audio));
    hw.PrintLine("feed-forward %d ms  convolution %d ms  attention %d ms  output %d ms",
                 (int)ms.feed_forward, (int)ms.convolution, (int)ms.attention, (int)ms.output);
}

// Turns the network's scores into one chord per frame the model read, left in
// `picks`, and prints the chords as segments: start, end, name. The model read
// every step-th frame of a clip that has clip_frames frames, so each answer
// stands for step frames. With several shifts the decoder reads the average of
// the runs in `summed`. Before the chords it prints fingerprints of the numbers at
// each stage: after each block and the scores (of the last run), the
// log-probabilities and the chords. The laptop build prints the same line, and
// the two must match. change_penalty and seventh_bonus are the decoder's two settings
// (decoder.h): every clip is decoded with the values given here, and only live chords
// the board started by itself pass others, from the Pod's knobs.
void DecodeAndPrint(const ChordTable &table, size_t frames, size_t step, size_t clip_frames, size_t shifts, float change_penalty = kChangePenalty,
                    float seventh_bonus = 0.0f)
{
    uint32_t scores_print = Fingerprint(scores, frames * kScores * sizeof(float));
    uint32_t start        = System::GetNow();
    float   *read         = shifts > 1 ? summed : scores;
    if(shifts > 1)
        MeanToLogProbabilities(summed, frames, shifts);
    else
        ToLogProbabilities(scores, frames, table.head_sizes);
    DecodeChords(table, read, frames, back, picks, change_penalty / step, seventh_bonus);
    hw.PrintLine("decoder ran in %d ms", (int)(System::GetNow() - start));
    hw.PrintLine("prints %08x %08x %08x %08x %08x %08x %08x", (unsigned)block_prints[0], (unsigned)block_prints[1], (unsigned)block_prints[2],
                 (unsigned)block_prints[3], (unsigned)scores_print, (unsigned)Fingerprint(read, frames * kScores * sizeof(float)),
                 (unsigned)Fingerprint(picks, frames * sizeof(uint16_t)));
    for(size_t first = 0; first < frames; first = SegmentEnd(picks, frames, first))
    {
        size_t end  = SegmentEnd(picks, frames, first);
        float  from = first * step / kFramesPerSecond;
        float  to   = (end < frames ? end * step : clip_frames) / kFramesPerSecond;
        hw.PrintLine("chord " FLT_FMT3 " " FLT_FMT3 " %s", FLT_VAR3(from), FLT_VAR3(to), table.chords[picks[first]].name);
    }
    // What the Pod's lights show for the clip's last chord (firmware/common/chord_lights.h). The lights
    // themselves are lit only while live chords run. The line is printed for every clip, so the laptop
    // can check the colours.
    const Chord      &last = table.chords[picks[frames - 1]];
    const ChordLights now  = LightsOf(last);
    hw.PrintLine("lights %s root %d %d %d triad %d %d %d seventh %d", last.name, now.root.red, now.root.green, now.root.blue, now.triad.red,
                 now.triad.green, now.triad.blue, now.seventh);
    // And how the screen writes that chord (firmware/common/chord_screen.h). Like the lights, the screen
    // shows chords only while live chords run, and the line is printed for every clip.
    char written[kScreenText];
    WriteChordName(last.name, written);
    hw.PrintLine("screen %s %s", last.name, written);
}

// The Pod's two lights: red, green and blue of LED 1, then of LED 2. A pin held low lights its colour.
const Pin   kLightPins[6] = {seed::D20, seed::D19, seed::D18, seed::D17, seed::D24, seed::D23};
GPIO        light_pins[6];
ChordLights lights;   // what the lights show: the chord at the end of the last live window
uint32_t    light_ms; // blocks of sound since live chords started: the codec hands over 1,000 a second

// Sets the six pins for this millisecond. Called once for every block of sound, inside the audio
// interrupt: a colour at level L of kLightFull is lit for L of every kLightFull calls.
void ShowLights()
{
    const Light   one = lights.root, two = TriadLightAt(lights, light_ms);
    const uint8_t levels[6] = {one.red, one.green, one.blue, two.red, two.green, two.blue};
    const uint8_t turn      = light_ms % kLightFull;
    for(size_t i = 0; i < 6; i++) light_pins[i].Write(levels[i] <= turn);
    light_ms++;
}

// Both lights off, with the pins set here: the audio interrupt may not be running.
void LightsOff()
{
    lights = ChordLights{};
    for(GPIO &pin : light_pins) pin.Write(true);
}

// Runs inside the audio interrupt while live chords run: sets the new samples aside,
// left and right averaged, passes the sound on to the output, and keeps the Pod's
// lights lit. The codec's first block is left out, as in HearAudio.
void HearLive(AudioHandle::InputBuffer in, AudioHandle::OutputBuffer out, size_t size)
{
    ShowLights();
    if(heard_first_block)
    {
        heard_first_block = false;
        for(size_t i = 0; i < size; i++) out[0][i] = out[1][i] = 0.0f;
        return;
    }
    for(size_t i = 0; i < size; i++)
    {
        live_heard[live_in & (kLiveHeardRoom - 1)] = 0.5f * (in[0][i] + in[1][i]);
        live_in                                    = live_in + 1;
        out[0][i]                                  = in[0][i];
        out[1][i]                                  = in[1][i];
    }
}

// Moves what the codec has delivered since the last call through the resampler into
// live_ring. If more waited than live_heard holds, the oldest of it is gone, and a
// line says how much.
void TakeHeard()
{
    uint32_t in = live_in;
    if(in - live_out > kLiveHeardRoom)
    {
        hw.PrintLine("live lost %u samples of the codec's", (unsigned)(in - live_out - kLiveHeardRoom));
        live_out = in - kLiveHeardRoom;
    }
    while(live_out != in)
    {
        float sample = live_heard[live_out & (kLiveHeardRoom - 1)], resampled;
        live_out     = live_out + 1;
        live_loudest = fmaxf(live_loudest, fabsf(sample));
        if(Resample(resampler, sample, &resampled)) live_ring[live_count++ & (kLiveRoom - 1)] = Sample16(resampled);
    }
}

// The Pod's two knobs (firmware/common/chord_knobs.h): knob 1 on D21, knob 2 on D15. They are
// read only while live chords run, and are stopped again after: a clip's time is not theirs.
// The converter is set up every time it is started. Stopping it clears the setting that
// passes its readings on to memory, and only the set-up writes that setting: started again
// without it, the converter runs and the readings stay what they were at the stop.
const Pin kKnobPins[2] = {seed::D21, seed::D15};
void StartKnobs()
{
    AdcChannelConfig channels[2];
    for(size_t i = 0; i < 2; i++) channels[i].InitSingle(kKnobPins[i]);
    hw.adc.Init(channels, 2);
    hw.adc.Start();
}

// Live chords: listens without a stop, with the LED on, until the laptop says stop.
// Again and again it takes the last `window` frames of sound (fewer at the start),
// runs them as one clip through the front end, the network and the decoder, and
// prints that clip's chords between a line "live window ..." and "clip done". The
// chord at the window's end goes onto the Pod's two lights and its screen. The
// sound that arrives meanwhile is kept and is in the next window, so nothing is
// missed; the windows overlap. The board works while it listens here, which RecordClip
// avoids: a silent input is noisier for it (see RecordClip). The last window's sound
// stays in sent_audio, so the laptop can ask for it and check the answer.
// With `knobs`, each window is decoded with what the Pod's two knobs say (StartKnobs). A line
// "knobs change <n> seventh <n>" says their positions for every window, also a quiet one,
// and the screen's bottom line shows them while either is off the middle. Without, and with
// both knobs in the middle, a window is decoded as every clip is.
// With `alone` the board runs this by itself: it also ends, after the window it is on, when
// a program on the laptop opens the port or sends a message.
void RunLive(const ChordTable &table, size_t step, size_t window, size_t pool, bool whole, size_t shifts, size_t keep_step, bool exact, bool knobs = false, bool alone = false)
{
    StartResampler(resampler);
    live_in = live_out = live_count = 0;
    live_loudest       = 0.0f;
    heard_first_block  = true;
    light_ms           = 0;
    LightsOff();
    char windows[kScreenText], turned[kScreenText]; // the screen's bottom line: "5 s window", or the knobs' positions
    int  change = 0, seventh = 0;                    // the knobs' positions: 0 is the middle
    WriteWindow(window / kFramesPerSecond, windows);
    ShowState("Listening", windows);
    hw.SetLed(true);
    hw.StartAudio(HearLive);
    hw.PrintLine("live started: windows of up to %d frames", (int)window);
    if(knobs)
        StartKnobs();
    else
        hw.PrintLine("knobs not read: no screen found");
    while(!inbox.stop && !(alone && LaptopAsks()))
    {
        TakeHeard();
        size_t frames = live_count / kHop < window ? live_count / kHop : window;
        if(frames < kLiveLeast)
        {
            System::Delay(10);
            continue;
        }
        uint32_t began = System::GetNow(), end = live_count;
        for(size_t i = 0, n = frames * kHop; i < n; i++) sent_audio[i] = live_ring[(end - n + i) & (kLiveRoom - 1)];
        hw.PrintLine("live window ends at sample %u, loudest " FLT_FMT3, (unsigned)end, FLT_VAR3(live_loudest));
        live_loudest = 0.0f;
        RunFrontend(sent_audio, frames, keep_step, exact);
        audio_frames = frames;
        size_t kept  = FramesKept(frames, keep_step);
        hw.PrintLine("clip %d frames, pool %d, features %08x", (int)frames, (int)pool, (unsigned)Fingerprint(sent_features, kept * kCqtBins * sizeof(float)));
        hw.PrintLine("live peak " FLT_FMT(4), FLT_VAR(4, frontend.peak));
        if(knobs)
        {
            change  = KnobPosition(hw.adc.GetFloat(0), change);
            seventh = KnobPosition(hw.adc.GetFloat(1), seventh);
            hw.PrintLine("knobs change %+d seventh %+d", change, seventh);
        }
        if(frontend.peak < kLiveQuiet)
        {
            hw.PrintLine("live quiet: below " FLT_FMT(4), FLT_VAR(4, kLiveQuiet));
            hw.PrintLine("chord " FLT_FMT3 " " FLT_FMT3 " N", FLT_VAR3(0.0f), FLT_VAR3(frames / kFramesPerSecond));
            lights = ChordLights{};
            ShowState("No chord", "the input is quiet");
        }
        else
        {
            size_t read = keep_step > 1 ? kept : KeepEveryNth(sent_features, frames, step);
            RunNetwork(sent_features + (int)kFirstBin, kCqtBins, read, pool, whole, shifts, table.head_sizes, frames / kFramesPerSecond);
            DecodeAndPrint(table, read, step, frames, shifts, PenaltyAt(change), BonusAt(seventh));
            lights = LightsOf(table.chords[picks[read - 1]]); // the chord sounding now: light 1 its root, light 2 its triad and seventh
            WriteKnobs(change, seventh, turned);
            ShowChord(table.chords[picks[read - 1]], change || seventh ? turned : windows); // and its name on the screen
        }
        hw.PrintLine("live window took %d ms", (int)(System::GetNow() - began));
        hw.PrintLine("clip done");
    }
    hw.StopAudio();
    if(knobs) hw.adc.Stop();
    hw.SetLed(false);
    LightsOff();
    hw.PrintLine("live stopped after %u samples", (unsigned)live_count);
}

// Live chords by itself, in windows of 5 s, until the laptop is there for the board. From
// then on the board serves it, and every printed line waits for it again. A stop that ended
// this is answered by the loop in main.
void RunAlone(const ChordTable &table, size_t step)
{
    silent = true;
    RunLive(table, step, kOwnWindow, kOwnPool, true, 1, step, false, screen_wire.there, true);
    silent = false;
    LaptopLog::WaitForReader();
    ShowState("Ready", "");
    inbox.live = false;
}

// Runs the test clip stored next to the model and compares the scores and the chords with
// what PyTorch gives for the same clip. This shows the model in the flash is intact. It runs
// float attention with one key for each frame read, not the 16-bit attention that clips are run with.
// The clip holds only the frames the model reads: every step-th frame of its sound.
void CheckAgainstPyTorch(const uint8_t *clip_bytes, const ChordTable &table, size_t step)
{
    // Step 1: find the parts of the test clip, in the order tools/make_models/export_model.py writes them
    const uint32_t *clip           = (const uint32_t *)clip_bytes;
    size_t          frames         = clip[0];
    const uint32_t *head_sizes     = clip + 1;
    const float    *features       = (const float *)(clip + 1 + kHeadCount);
    const float    *original       = features + frames * kBins;   // PyTorch's scores with its original weights
    const float    *same_8bit      = original + frames * kScores; // and with the rounded weights used here (8, 4 or 3 bits)
    const uint16_t *picks_original = (const uint16_t *)(same_8bit + frames * kScores);
    const uint16_t *picks_8bit     = picks_original + frames;
    if(frames > kMaxKeys) GiveUp("the test clip has more frames than this program has room for");

    // Step 2: run the network and compare its scores with PyTorch's
    hw.PrintLine("test clip: %d frames", (int)frames);
    RunNetwork(features, kBins, frames, 1, false, 1, head_sizes, frames * step / kFramesPerSecond);
    size_t count = frames * kScores;
    hw.PrintLine("scores against PyTorch with the same rounded weights: largest difference " FLT_FMT(4) ", heads agree on %d of %d frames",
                 FLT_VAR(4, LargestDifference(scores, same_8bit, count)),
                 (int)AgreeingFrames(scores, same_8bit, frames, kScores, head_sizes), (int)frames);
    hw.PrintLine("scores against the original PyTorch model: largest difference " FLT_FMT(4) ", heads agree on %d of %d frames",
                 FLT_VAR(4, LargestDifference(scores, original, count)),
                 (int)AgreeingFrames(scores, original, frames, kScores, head_sizes), (int)frames);

    // Step 3: decode, and compare the chords with the original decoder's
    DecodeAndPrint(table, frames, step, frames * step, 1);
    hw.PrintLine("chords against PyTorch with the same rounded weights: same on %d of %d frames. Against the original model: %d of %d",
                 (int)SamePicks(picks, picks_8bit, frames), (int)frames, (int)SamePicks(picks, picks_original, frames), (int)frames);
}

// Checks the network and the decoder against PyTorch once, then runs every clip
// the laptop sends, as features or as audio, or records one from the audio input
// when the laptop asks, and prints its chords. Asked for live chords, it listens
// without a stop and names the chords of window after window (RunLive).
// tools/board/board_check.py and the app send clips, tools/board/listen.py asks for recordings, and
// tools/board/cable_check.py also asks for the recorded audio back.
int main(void)
{
    // true selects the 480 MHz clock. Plain Init() runs at 400 MHz.
    hw.Init(true);
    EnableRemoteFlash();
    ListenForClips(sent_features, sent_audio, kMaxClipFrames);
    inbox.takes_live = true;
    for(size_t i = 0; i < 6; i++) light_pins[i].Init(kLightPins[i], GPIO::Mode::OUTPUT);
    LightsOff();
    // The screen's first picture is sent whole, and timed.
    StartScreen(screen_wire);
    uint32_t screen_start = System::GetNow();
    ShowState("Starting", "");
    uint32_t screen_ms = System::GetNow() - screen_start;
    // With a computer on the USB socket the program waits here, 5 s at most, for a program on
    // the laptop to open the port. If one does, every line waits for it, so the laptop misses
    // none. If none does, or there is no computer (a charger, a battery), the board goes on by
    // itself: it prints nothing, and after the built-in check it names live chords.
    WatchForReader();
    hw.StartLog(false);
    bool laptop = ComputerOnUsb(kUsbPatience);
    if(laptop)
    {
        ShowState("Waiting", "for the laptop");
        laptop = LaptopWithin(kAlonePatience);
    }
    if(laptop)
        LaptopLog::WaitForReader();
    else
        silent = true;
    if(screen_wire.there)
        hw.PrintLine("screen found: its first picture, all %d pages, took %d ms", (int)kScreenPages, (int)screen_ms);
    else
        hw.PrintLine("no screen found");

    // Step 1: find data.bin in the flash, copy the model into the SDRAM and point the network at it
    DataFile data;
    if(!OpenData(kDataInFlash, &data)) GiveUp("no data file is in the flash. Delete build/data.flashed and run tools/flash.sh chordformer again");
    size_t model_bytes = data.model_bytes;
    WriteModelName(model_bytes, data.step, screen_top);
    ShowState("Checking", "the model");
    if(model_bytes > kModelRoom) GiveUp("the model is larger than the room set aside for it");
    memcpy(model_ram, data.model, model_bytes);
    if(!LoadModel(model_ram, &model, model_floats, kModelFloats)) GiveUp("the model is not the shape this code expects");
    ChordTable table = LoadChords(data.chords);
    if(table.count > kMaxChords) GiveUp("there are more chords than this program has room for");
    hw.PrintLine("clock %d Hz  model %d bytes in SDRAM", (int)System::GetSysClkFreq(), (int)model_bytes);
    model_sum = Adler32(model_ram, model_bytes); // of the copy the network reads
    if(model.widened) hw.PrintLine("the model's %d floats are stored in 16 bits, widened here to 32", (int)model.widened);
    hw.PrintLine("hidden units in the eight feed-forward modules: %d %d %d %d %d %d %d %d",
                 (int)model.blocks[0].ffn1.in.rows, (int)model.blocks[0].ffn2.in.rows, (int)model.blocks[1].ffn1.in.rows, (int)model.blocks[1].ffn2.in.rows,
                 (int)model.blocks[2].ffn1.in.rows, (int)model.blocks[2].ffn2.in.rows, (int)model.blocks[3].ffn1.in.rows, (int)model.blocks[3].ffn2.in.rows);
    hw.PrintLine("convolution channels in the four blocks: %d %d %d %d  attention heads: %d %d %d %d",
                 (int)model.blocks[0].conv_out.cols, (int)model.blocks[1].conv_out.cols, (int)model.blocks[2].conv_out.cols, (int)model.blocks[3].conv_out.cols,
                 (int)(model.blocks[0].attn_out.cols / kHeadWidth), (int)(model.blocks[1].attn_out.cols / kHeadWidth),
                 (int)(model.blocks[2].attn_out.cols / kHeadWidth), (int)(model.blocks[3].attn_out.cols / kHeadWidth));

    if(data.step > 1) hw.PrintLine("the model reads every %d-th frame", (int)data.step);

    // Step 2: the built-in check
    CheckAgainstPyTorch(data.clip, table, data.step);
    hw.PrintLine("ready for clips of up to %d frames and %d attention keys, of which the model reads at most %d frames", (int)kMaxClipFrames, (int)kMaxKeys, (int)kMaxFrames);
    ShowState("Ready", "");

    // With no laptop to ask for anything, the board listens to its line input and names live
    // chords on its lights and its screen. A program on the laptop that opens the port later
    // ends that, and is then served as usual. In live chords, by itself or when the laptop asks,
    // the Pod's two knobs set how readily the chord changes and how readily a seventh is named.
    // They count only where the screen is there to show their positions: a board with no Pod
    // has nothing on those two pins and would read noise.
    if(!laptop) RunAlone(table, data.step);

    // Step 3: run each clip the laptop sends. A clip that comes as audio, or is
    // recorded here, goes through the front end first. The spectrogram's fingerprint
    // lets the laptop see that it arrived unchanged, or that the front end
    // computed what the laptop's did.
    // When the laptop's program has closed the port, and none has opened it for 5 s, the
    // board names live chords by itself again. That needs the port to have been seen open: a
    // computer that does not say when a program opens it is served for good.
    uint32_t last_asked = System::GetNow();
    while(1)
    {
        System::Delay(1);
        if(DropStalledClip()) hw.PrintLine("clip dropped: its bytes stopped arriving");
        if(LaptopAsks())
            last_asked = System::GetNow();
        else if(reader_seen && System::GetNow() - last_asked > kAlonePatience)
        {
            RunAlone(table, data.step);
            last_asked = System::GetNow();
        }
        if(!inbox.ready) continue;
        if(inbox.send_back)
        {
            SendAudioBack();
            hw.PrintLine("clip done");
            inbox.send_back = inbox.ready = false;
            continue;
        }
        if(inbox.memory || inbox.bench)
        {
            if(inbox.memory) ReportMemory(model_bytes);
            if(inbox.bench) BenchLayers(data.model);
            hw.PrintLine("clip done");
            inbox.memory = inbox.bench = inbox.ready = false;
            continue;
        }
        if(inbox.stop && !inbox.live) // a stop with no live chords running: nothing to end
        {
            hw.PrintLine("clip done");
            inbox.stop = inbox.ready = false;
            continue;
        }
        size_t frames = inbox.frames, pool = inbox.pool, shifts = inbox.shifts;
        bool   whole = inbox.whole, tuned = inbox.tuned, heard_here = inbox.record || inbox.is_audio;

        // A clip whose spectrogram is computed here can have only the frames the model
        // reads kept, all of them computed (exact) or only those.
        size_t keep_step = heard_here && (inbox.keep_read || inbox.compute_read) ? data.step : 1;
        bool   exact     = keep_step > 1 && !inbox.compute_read;
        if(inbox.live)
        {
            size_t live_step = inbox.keep_read || inbox.compute_read ? data.step : 1;
            if(frames > kLiveRoom / kHop - 1 || (frames + data.step - 1) / data.step > kMaxFrames || Keys((frames + data.step - 1) / data.step, pool) > kMaxKeys)
                hw.PrintLine("clip refused: a live window has at most %d frames", (int)(kLiveRoom / kHop - 1));
            else
            {
                RunLive(table, data.step, frames, pool, whole, shifts, live_step, live_step > 1 && !inbox.compute_read, screen_wire.there);
                ShowState("Ready", "");
            }
            hw.PrintLine("clip done");
            inbox.live = inbox.stop = inbox.ready = false;
            continue;
        }
        char length[32];
        int  tenths = (int)(frames * 10 / kFramesPerSecond + 0.5f); // the clip's length in tenths of a second, for the screen
        snprintf(length, sizeof(length), "%d.%d s of sound", tenths / 10, tenths % 10);
        if(inbox.record)
        {
            ShowState("Recording", length); // drawn before the recording starts: the board hears its own work
            RecordClip(frames);
        }
        ShowState("Working", length);
        if(heard_here)
        {
            if(keep_step > 1) hw.PrintLine(exact ? "front end keeps only the frames the model reads" : "front end computes only the frames the model reads");
            RunFrontend(sent_audio, frames, keep_step, exact);
            audio_frames = frames;
        }
        if(whole) hw.PrintLine("attention on 16-bit whole numbers");
        if(shifts > 1) hw.PrintLine("averaging %d runs, on the clip slid by semitones", (int)shifts);
        size_t kept = FramesKept(frames, keep_step); // frames whose bins sent_features holds
        hw.PrintLine("clip %d frames, pool %d, features %08x", (int)frames, (int)pool, (unsigned)Fingerprint(sent_features, kept * kCqtBins * sizeof(float)));
        size_t read   = keep_step > 1 ? kept : KeepEveryNth(sent_features, frames, data.step); // the frames the model reads
        int    tuning = tuned ? TuningOf(sent_features, read, kCqtBins) : 0;
        if(tuned) hw.PrintLine("tuning %d bins", tuning);
        if(read > kMaxFrames)
            hw.PrintLine("clip refused: the model reads %d of its frames and there is room for %d", (int)read, (int)kMaxFrames);
        else if(Keys(read, pool) > kMaxKeys)
            hw.PrintLine("clip refused: it needs %d attention keys and there is room for %d", (int)Keys(read, pool), (int)kMaxKeys);
        else
        {
            RunNetwork(sent_features + (int)kFirstBin + tuning, kCqtBins, read, pool, whole, shifts, table.head_sizes, frames / kFramesPerSecond);
            DecodeAndPrint(table, read, data.step, frames, shifts);
        }
        ShowState("Ready", "");
        hw.PrintLine("clip done");
        inbox.ready = false;
    }
}
