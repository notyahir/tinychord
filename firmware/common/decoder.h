#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "chordformer.h"

// ChordFormer's chord decoder: turns the network's scores into one chord per
// frame. It is a port of extractors/xhmm_ismir.py from the ChordFormer source,
// for the way that file is used here: no beat information. NOTICE.txt has its licence.

const float  kChangePenalty = 30.0f; // what the decoder charges for switching chord between two frames of the model as released
const size_t kMaxChords     = 512;
const size_t kSeventhHead   = 2;     // which of the six heads says the seventh: 0 none, 1 major, 2 flat, 3 diminished

// One chord the decoder can choose, as stored in data.bin's chord table: the class it wants
// from each of the six heads (-1 where a head has no say), and its name.
struct Chord
{
    int32_t wanted[kHeadCount];
    char    name[16];
};

struct ChordTable
{
    size_t          count;
    const uint32_t *head_sizes;
    const Chord    *chords;
};

// Points a ChordTable at the chord table inside data.bin. Nothing is copied.
inline ChordTable LoadChords(const uint8_t *file)
{
    const uint32_t *words = (const uint32_t *)file;
    ChordTable      table;
    table.count      = words[0];
    table.head_sizes = words + 1;
    table.chords     = (const Chord *)(words + 1 + kHeadCount);
    return table;
}

// Replaces every frame's scores with log-probabilities, one softmax per head.
inline void ToLogProbabilities(float *scores, size_t frames, const uint32_t *head_sizes)
{
    for(size_t t = 0; t < frames; t++)
    {
        float *head = scores + t * kScores;
        for(size_t h = 0; h < kHeadCount; h++)
        {
            float best = head[0];
            for(size_t i = 1; i < head_sizes[h]; i++) best = fmaxf(best, head[i]);
            float total = 0.0f;
            for(size_t i = 0; i < head_sizes[h]; i++) total += ExpOfNegative(head[i] - best);
            float shift = best + LogOf(total);
            for(size_t i = 0; i < head_sizes[h]; i++) head[i] -= shift;
            head += head_sizes[h];
        }
    }
}

// Shifts. The front end has 3 bins to the semitone and computes
// 18 bins beyond each end of what the model reads. So the network can be run on
// the same clip slid by a few semitones with no new audio work: its input starts
// 3 bins higher for each semitone. Slid up by s, the music sounds s semitones
// lower to the network, and the root or bass note it names stands for the one s
// semitones above. Each run's probabilities are turned back that way and the runs
// are averaged before decoding. The network does not treat all keys alike: on jazz
// and on the iReal renders the average scores higher than any one run, and on
// GuitarSet it does not.

const size_t kMaxShifts      = 11; // 5 semitones each way and none. The sixth would leave no spare bin for the clip's tuning (TuningOf in frontend.h)
const size_t kBinsToSemitone = 3;

// The semitones the input is slid by in run number `run` of several: 0, -1, +1, -2, +2 and so on.
inline int ShiftOf(size_t run) { return run % 2 == 1 ? -(int)((run + 1) / 2) : (int)(run / 2); }

// Adds one run's answers to a running total: for each frame and head, the
// probabilities (one softmax per head), each put where it belongs once the music
// is moved back up by `semitones`. The first head holds "no chord" and then 12
// roots for each kind of triad, the second "none" and then 12 bass notes. The
// other four do not depend on the key.
inline void AddTurnedBack(const float *scores, size_t frames, const uint32_t *head_sizes, int semitones, float *total)
{
    const size_t up = (size_t)((semitones % 12) + 12) % 12;
    for(size_t t = 0; t < frames; t++)
    {
        const float *head = scores + t * kScores;
        float       *sum  = total + t * kScores;
        for(size_t h = 0; h < kHeadCount; h++)
        {
            float part[kScores];
            float best = head[0], all = 0.0f;
            for(size_t i = 1; i < head_sizes[h]; i++) best = fmaxf(best, head[i]);
            for(size_t i = 0; i < head_sizes[h]; i++)
            {
                part[i] = ExpOfNegative(head[i] - best);
                all += part[i];
            }
            for(size_t i = 0; i < head_sizes[h]; i++)
            {
                size_t to = h < 2 && i > 0 ? 1 + (i - 1) / 12 * 12 + ((i - 1) % 12 + up) % 12 : i;
                sum[to] += part[i] / all;
            }
            head += head_sizes[h];
            sum += head_sizes[h];
        }
    }
}

// Turns the total of several runs' probabilities into what the decoder reads: the
// logarithm of their mean. Nothing counts as less likely than 1e-30.
inline void MeanToLogProbabilities(float *total, size_t frames, size_t runs)
{
    const float share = 1.0f / (float)runs;
    for(size_t i = 0; i < frames * kScores; i++) total[i] = LogOf(fmaxf(total[i] * share, 1e-30f));
}

// How well one chord fits one frame: the sum of the log-probabilities of the
// classes it wants, one from each head that has a say.
inline float Fit(const Chord &chord, const float *log_probabilities, const uint32_t *head_sizes)
{
    float fit = 0.0f;
    for(size_t h = 0; h < kHeadCount; h++)
    {
        if(chord.wanted[h] >= 0) fit += log_probabilities[chord.wanted[h]];
        log_probabilities += head_sizes[h];
    }
    return fit;
}

// Whether a chord of the table has a seventh.
inline bool HasSeventh(const Chord &chord)
{
    return chord.wanted[kSeventhHead] > 0;
}

// Picks one chord per frame. Staying on a chord is free and switching costs
// change_penalty, so a new chord has to fit clearly better before the decoder
// moves to it. The first frame is always chord 0, "no chord", as in the original.
// A model that reads every N-th frame is decoded with kChangePenalty / N: each of
// its frames stands for N, so its fit counts N times against the same penalty.
// seventh_bonus is added to the fit of every chord that has a seventh, on every
// frame: above 0 the decoder names sevenths more readily, below 0 less. It is in
// the units of the fit, the logarithm of a probability. At 0 it changes nothing.
// back is scratch memory of frames * table.count entries.
inline void DecodeChords(const ChordTable &table, const float *log_probabilities, size_t frames, uint16_t *back, uint16_t *picks,
                         float change_penalty = kChangePenalty, float seventh_bonus = 0.0f)
{
    // Step 1: the best total so far for a path ending on each chord, and each chord's bonus
    float  best[kMaxChords], bonus[kMaxChords];
    size_t leader = 0;
    for(size_t j = 0; j < table.count; j++) best[j] = -INFINITY;
    for(size_t j = 0; j < table.count; j++) bonus[j] = HasSeventh(table.chords[j]) ? seventh_bonus : 0.0f;
    best[0] = Fit(table.chords[0], log_probabilities, table.head_sizes);

    // Step 2: frame by frame, each chord either continues its own path or takes over the leader's
    // path at a cost
    for(size_t t = 1; t < frames; t++)
    {
        const float *frame       = log_probabilities + t * kScores;
        float        change      = best[leader] - change_penalty;
        float        top         = -INFINITY;
        size_t       next_leader = 0;
        for(size_t j = 0; j < table.count; j++)
        {
            bool stay                 = best[j] > change;
            back[t * table.count + j] = (uint16_t)(stay ? j : leader);
            best[j]                   = (stay ? best[j] : change) + Fit(table.chords[j], frame, table.head_sizes) + bonus[j];
            if(best[j] > top)
            {
                top         = best[j];
                next_leader = j;
            }
        }
        leader = next_leader;
    }

    // Step 3: walk back from the best final chord to read off the path
    picks[frames - 1] = (uint16_t)leader;
    for(size_t t = frames - 1; t > 0; t--) picks[t - 1] = back[t * table.count + picks[t]];
}

// Returns the frame after the last one of the segment that starts at `first`:
// a segment is a run of frames with the same chord.
inline size_t SegmentEnd(const uint16_t *picks, size_t frames, size_t first)
{
    size_t end = first + 1;
    while(end < frames && picks[end] == picks[first]) end++;
    return end;
}
