#pragma once
#include "chordformer.h"
#include "decoder.h"
#include "frontend_tables.h"
#include "remote_flash.h"

// Receives a clip from the laptop over the USB serial port, so that any clip can
// be run on the real board without flashing it in. A clip comes as a spectrogram the
// laptop computed, or as audio for the board's own front end. The laptop can also
// ask the board to record the clip itself from its audio input:
//   "tinychord:clip",   a 4-byte frame count, a 4-byte pool, then frames * kCqtBins floats
//   "tinychord:audio",  a 4-byte frame count, a 4-byte pool, then frames * kHop 16-bit samples
//                       of 22,050 Hz audio
//   "tinychord:record", a 4-byte frame count, a 4-byte pool, and nothing more
// The pool is how many frames read share one attention key and value (see RunModel).
// Flags added to it ask for more:
//   kWholeAttention     attention on 16-bit whole numbers (AddAttention16)
//   kOneMoreShift       added once or more: that many more runs on the clip slid by semitones,
//                       their answers averaged (see decoder.h)
//   kFollowTuning       the input starts a bin higher or lower when the clip's music is tuned
//                       that way (TuningOf in frontend.h)
//   kKeepReadFrames     for audio sent or recorded: the front end keeps only the frames the model
//                       reads, computing every frame all the same so that they are the usual numbers
//   kComputeReadFrames  for audio sent or recorded: the front end computes only those frames
//                       (StartClip in frontend.h)
// The other messages carry nothing more, except that live carries a frame count and a pool:
//   "tinychord:heard"   send back the audio of the last clip that came as audio or was recorded
//   "tinychord:memory"  how far each buffer and the stack reached since the last such message
//   "tinychord:bench"   seven layers' multiplies timed with their weights in each kind of memory
//   "tinychord:live"    listen without stopping and, again and again, name the chords of the last
//                       so many frames of sound (the window). Only in a program that sets takes_live
//   "tinychord:stop"    end that
// The senders are the tools of tools/board/ (board_check.py, listen.py, cable_check.py, layer_bench.py) and the app
// (tools/app/server.py, chords_of.py, chords_live.py).

const char     kClipCommand[]  = "tinychord:clip";
const char     kAudioCommand[] = "tinychord:audio";
const char     kRecordCommand[] = "tinychord:record";
const char     kHeardCommand[]  = "tinychord:heard";
const char     kMemoryCommand[] = "tinychord:memory";
const char     kBenchCommand[]  = "tinychord:bench";
const char     kLiveCommand[]   = "tinychord:live";
const char     kStopCommand[]   = "tinychord:stop";
const uint32_t kWholeAttention = 0x10000;
const uint32_t kOneMoreShift   = 0x20000;
const uint32_t kFollowTuning   = 0x1000000;
const uint32_t kComputeReadFrames = 0x2000000;
const uint32_t kKeepReadFrames    = 0x4000000;

struct ClipInbox
{
    float            *features; // where a clip's spectrogram is put
    int16_t          *audio;    // where a clip's audio is put
    size_t            room;     // how many frames fit in either
    size_t            feature_room; // how many frames a clip sent as a spectrogram may have, if fewer
    volatile bool     is_audio; // the clip that is arriving or has arrived is audio
    volatile bool     record;   // the laptop asked for a clip to be recorded here instead
    volatile bool     send_back; // the laptop asked for the last clip's audio instead of sending a clip
    volatile bool     memory;   // or for how far the buffers reached
    volatile bool     bench;    // or for the layer timings
    bool              takes_live; // this program has a live mode
    volatile bool     live;     // the laptop asked for live chords: frames is the window
    volatile bool     stop;     // the laptop asked for live chords to end
    volatile size_t   frames;   // frames in the clip that is arriving or has arrived
    volatile size_t   pool;     // the pool the laptop asked for with that clip
    volatile bool     whole;    // and whether it asked for attention on 16-bit whole numbers
    volatile size_t   shifts;   // and how many runs to average: 1 unless it asked for more
    volatile bool     tuned;    // and whether it asked for the input to follow the clip's tuning
    volatile bool     keep_read;    // and whether the front end should keep only the frames the model reads
    volatile bool     compute_read; // or compute only those
    volatile size_t   wanted;   // bytes still to come, 0 when no clip is on its way
    volatile size_t   received; // bytes that have arrived so far
    volatile bool     ready;    // a whole clip has arrived and has not been used yet
    volatile uint32_t last_ms;  // when bytes last arrived
};
static ClipInbox inbox;

// Runs inside the USB interrupt for every packet from the laptop that is not the flash command.
inline void ClipBytes(uint8_t *bytes, uint32_t *length)
{
    uint8_t *p = bytes;
    size_t   n = *length;
    if(inbox.wanted == 0)
    {
        // No clip is on its way, so only the start of one means anything
        const size_t clip = sizeof(kClipCommand) - 1, audio = sizeof(kAudioCommand) - 1, record = sizeof(kRecordCommand) - 1;
        const size_t heard = sizeof(kHeardCommand) - 1;
        if(!inbox.ready && n >= heard && memcmp(p, kHeardCommand, heard) == 0)
        {
            inbox.send_back = inbox.ready = true;
            return;
        }
        const size_t memory = sizeof(kMemoryCommand) - 1, bench = sizeof(kBenchCommand) - 1;
        if(!inbox.ready && n >= memory && memcmp(p, kMemoryCommand, memory) == 0)
        {
            inbox.memory = inbox.ready = true;
            return;
        }
        if(!inbox.ready && n >= bench && memcmp(p, kBenchCommand, bench) == 0)
        {
            inbox.bench = inbox.ready = true;
            return;
        }
        // Stop is taken while live chords run, which is while ready is still set
        const size_t stop = sizeof(kStopCommand) - 1, live = sizeof(kLiveCommand) - 1;
        if(n >= stop && memcmp(p, kStopCommand, stop) == 0)
        {
            inbox.stop = inbox.ready = true;
            return;
        }
        bool         is_clip   = n >= clip + 8 && memcmp(p, kClipCommand, clip) == 0;
        bool         is_audio  = n >= audio + 8 && memcmp(p, kAudioCommand, audio) == 0;
        bool         is_record = n >= record + 8 && memcmp(p, kRecordCommand, record) == 0;
        bool         is_live   = inbox.takes_live && n >= live + 8 && memcmp(p, kLiveCommand, live) == 0;
        if(inbox.ready || (!is_clip && !is_audio && !is_record && !is_live)) return;
        const size_t name = is_live ? live : is_record ? record : is_audio ? audio : clip;
        uint32_t     frames, pool;
        memcpy(&frames, p + name, 4);
        memcpy(&pool, p + name + 4, 4);
        bool     tuned  = (pool & kFollowTuning) != 0;
        bool     whole  = (pool & kWholeAttention) != 0;
        bool     keep_read = (pool & kKeepReadFrames) != 0, compute_read = (pool & kComputeReadFrames) != 0;
        uint32_t shifts = (pool & (kFollowTuning - 1)) / kOneMoreShift + 1;
        pool &= kWholeAttention - 1;
        if(frames == 0 || frames > inbox.room || pool == 0 || shifts > kMaxShifts) return;
        if(is_clip && (!inbox.features || frames > inbox.feature_room)) return; // a build with no features buffer takes audio only
        inbox.is_audio = is_audio;
        inbox.record   = is_record;
        inbox.live     = is_live;
        inbox.frames   = frames;
        inbox.pool     = pool;
        inbox.whole    = whole;
        inbox.shifts   = shifts;
        inbox.tuned    = tuned;
        inbox.keep_read    = keep_read;
        inbox.compute_read = compute_read;
        inbox.wanted   = is_record || is_live ? 0 : is_audio ? frames * kHop * sizeof(int16_t) : frames * kCqtBins * sizeof(float);
        inbox.received = 0;
        p += name + 8;
        n -= name + 8;
        if(is_record || is_live)
        {
            inbox.ready = true;
            return;
        }
    }
    size_t take = n < inbox.wanted ? n : inbox.wanted;
    memcpy((inbox.is_audio ? (uint8_t *)inbox.audio : (uint8_t *)inbox.features) + inbox.received, p, take);
    inbox.received += take;
    inbox.wanted -= take;
    inbox.last_ms = daisy::System::GetNow();
    if(inbox.wanted == 0) inbox.ready = true;
}

// Starts accepting clips into the given memory: features hold kCqtBins floats a frame
// and audio kHop samples a frame. A clip sent as a spectrogram may have at most
// feature_frames frames when that is given and fewer. Without a features buffer only
// audio is taken. Call it after EnableRemoteFlash().
inline void ListenForClips(float *features, int16_t *audio, size_t room_frames, size_t feature_frames = 0)
{
    inbox.features     = features;
    inbox.audio        = audio;
    inbox.room         = room_frames;
    inbox.feature_room = feature_frames && feature_frames < room_frames ? feature_frames : room_frames;
    inbox.wanted       = 0;
    inbox.send_back    = false;
    inbox.memory       = false;
    inbox.bench        = false;
    inbox.live         = false;
    inbox.stop         = false;
    inbox.ready        = false;
    other_laptop_bytes = ClipBytes;
}

// Gives up on a clip whose bytes stopped arriving, so that the next one can start
// cleanly. Returns true when it dropped one.
inline bool DropStalledClip()
{
    if(inbox.wanted == 0 || daisy::System::GetNow() - inbox.last_ms < 3000) return false;
    inbox.wanted = 0;
    return true;
}
