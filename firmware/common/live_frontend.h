#pragma once
// The front end and the decoder for a stream, one sample in at a time. Built on frontend.h and decoder.h, unchanged.
// The streaming program (firmware/stream_live) and its laptop build (tools/laptop/stream_laptop.cpp) use it.
//
// The spectrogram runs over the whole session as one clip, computing every 4th frame (the frames the network reads)
// and keeping their magnitudes, all 288 bins, in `rows`. Each frame's window is centred on the frame, and the low
// octaves' windows are long, so a frame's lowest bins are complete only about 1.7 s after it. A step for frame f
// therefore runs 2 frames (46 ms) after f and takes, for each of the eight signals the front end follows, its latest
// complete frame: the bins of frame f - 4 * kSignalShift[s]. The streaming model was trained on clips made the same
// way.
//
// The level: each bin in decibels, against the loudest bin of the last kLevelFrames steps, or against the front
// end's quiet mark if they were all quieter, and nothing below -80 dB. In training, the clip's peak stood in for
// full scale.
//
// rows grow with the session: 1,152 bytes a frame read, 44.7 MB an hour. StartLive takes how many frames read fit.
#include "decoder.h"
#include "frontend.h"

const size_t kLiveStep    = 4;  // the network reads every 4th frame
const size_t kLevelFrames = 54; // steps the level looks back over: 5 s
const size_t kStepAfter   = 2;  // frames after its frame's centre a step runs

// The eight signals' bins (frontend.h: signal 0 the top 50 bins, then one octave each, downwards) and how many
// frames read each signal's bins come from behind the step's frame.
const size_t kSignalFirst[kSignals] = {238, 202, 166, 130, 94, 58, 22, 0};
const size_t kSignalEnd[kSignals]   = {288, 238, 202, 166, 130, 94, 58, 22};
const size_t kSignalShift[kSignals] = {0, 0, 1, 1, 2, 5, 9, 19};

struct LiveFrontend
{
    Frontend fe;
    float   *rows;               // magnitudes of every frame read so far: room * kCqtBins
    size_t   room;               // frames read the rows hold
    size_t   samples;            // samples taken
    size_t   next;               // the next step: frame read number `next`, frame kLiveStep * next
    float    peaks[kLevelFrames]; // the loudest bin of each of the last kLevelFrames steps, in decibels
};

inline void StartLive(LiveFrontend &lf, float *rows, size_t room)
{
    StartClip(lf.fe, rows, room * kLiveStep, kLiveStep, true, false);
    lf.rows    = rows;
    lf.room    = room;
    lf.samples = 0;
    lf.next    = 0;
    const float floor_db = Decibels(kQuietMark);
    for(size_t i = 0; i < kLevelFrames; i++) lf.peaks[i] = floor_db;
}

// Takes one 16-bit sample at 22,050 a second. When it completes a step, writes that step's kBins features (decibels,
// as the model reads them) and returns true. Returns false otherwise, and always once the rows are full.
inline bool PushLive(LiveFrontend &lf, int16_t sample, float *features)
{
    if(lf.next >= lf.room) return false;
    Push(lf.fe, 0, (float)sample * (1.0f / 32768.0f));
    lf.samples++;
    if(lf.samples != (lf.next * kLiveStep + kStepAfter) * kHop) return false;
    const size_t k = lf.next++;

    // Each signal's latest complete frame, in decibels
    float snapshot[kCqtBins], top = -INFINITY;
    for(size_t s = 0; s < kSignals; s++)
        for(size_t b = kSignalFirst[s]; b < kSignalEnd[s]; b++)
        {
            float magnitude = k >= kSignalShift[s] ? lf.rows[(k - kSignalShift[s]) * kCqtBins + b] : 0.0f;
            snapshot[b]     = Decibels(fmaxf(magnitude, kQuietest));
            top             = fmaxf(top, snapshot[b]);
        }

    // Against the loudest of the last kLevelFrames steps, or the quiet mark
    lf.peaks[k % kLevelFrames] = top;
    float reference            = Decibels(kQuietMark);
    for(size_t i = 0; i < kLevelFrames; i++) reference = fmaxf(reference, lf.peaks[i]);
    for(size_t b = 0; b < kBins; b++) features[b] = fmaxf(snapshot[kFirstBin + b] - reference, -kDepth);
    return true;
}

// The decoder's best-path search, one frame at a time (decoder.h, DecodeChords, step 2), showing its leader: the
// chord whose path is best so far. Nothing looks back, so a shown chord is never taken back.
struct LiveDecoder
{
    float  best[kMaxChords];
    size_t leader;
    size_t frames;
};

inline void StartDecoder(LiveDecoder &d)
{
    d.leader = 0;
    d.frames = 0;
}

// Takes one frame's scores (overwritten with log-probabilities) and returns the chord shown.
inline size_t StepDecoder(LiveDecoder &d, const ChordTable &table, float *scores, float change_penalty)
{
    ToLogProbabilities(scores, 1, table.head_sizes);
    if(d.frames++ == 0)
    {
        for(size_t j = 0; j < table.count; j++) d.best[j] = -INFINITY;
        d.best[0] = Fit(table.chords[0], scores, table.head_sizes); // the first frame is "no chord", as in DecodeChords
        d.leader  = 0;
        return 0;
    }
    float  change = d.best[d.leader] - change_penalty, top = -INFINITY;
    size_t next   = 0;
    for(size_t j = 0; j < table.count; j++)
    {
        d.best[j] = (d.best[j] > change ? d.best[j] : change) + Fit(table.chords[j], scores, table.head_sizes);
        if(d.best[j] > top)
        {
            top  = d.best[j];
            next = j;
        }
    }
    d.leader = next;
    return next;
}
