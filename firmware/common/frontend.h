#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "chordformer.h"
#include "frontend_tables.h"

// The audio front end: turns a clip of audio into the spectrogram, the network's input.
//
// It computes what librosa's hybrid_cqt computes with ChordFormer's settings, with the
// numbers librosa itself uses (frontend_tables.h): 288 bins, 36 to the octave,
// one frame every 512 samples of 22,050 Hz audio, in decibels below the loudest
// value. All 288 are kept. The model reads 252 of them, from bin 18, and can be
// shown the same clip a few semitones higher or lower by starting 3 bins higher or
// lower for each (see decoder.h).
//
// The audio is taken a sample at a time, so the work is spread over the clip and
// only the spectrogram is kept. Eight signals are followed: the audio, and the
// audio with its sample rate halved once, twice, and so on, seven times. The top
// 50 bins come from an FFT of the audio. Each octave below comes from an FFT of
// one of the halved signals. The lower the octave the lower the rate, so every
// FFT stays small while the lowest notes still get the three seconds of sound
// it takes to tell them apart.
//
// Two things librosa does with a whole recording are done per clip here: the
// loudest value is the clip's own, and the sound before and after the clip
// counts as silence. A third is left out: the tuning estimate librosa makes inside
// its transform, which lines the recording's pitch up with the nearest bin, a third
// of a semitone. tools/score/evaluate.py measures what these cost.
//
// One thing is added. A clip whose loudest value is below kQuietMark is measured
// against that mark, not against itself. Without it a silent input's noise fills
// the picture and the network names chords in it.
//
// A model that reads only every N-th frame can ask for only those frames (StartClip).

static_assert(kFirstHalving == 1, "every halved signal is taken to carry one octave");
static_assert(kHighWindow == kTwiddles, "the window below is read off the FFT's cosine table");
static_assert(kHighLastFft < kHighWindow / 2 && kLowLastFft < kOctaveWindow / 2, "RealBins stops short of the middle FFT bin");

// Optional timing of the front end's parts, for the board. A program that defines FRONTEND_PARTS and
// FRONTEND_CLOCK(), a cycle counter, before including this file gets frontend_parts: the cycles each
// part took since StartClip. The timers only read the counter around the same calls, so the numbers
// computed are the same with or without them.
#ifdef FRONTEND_PARTS
struct FrontendParts
{
    uint64_t halving; // the halving filters
    uint64_t frames;  // the frames' bins: TopBins and OctaveBins, their FFTs included
    uint64_t fft;     // the FFTs alone
};
static FrontendParts frontend_parts;
#define PART_START(t) const uint32_t t = FRONTEND_CLOCK()
#define PART_ADD(field, t) (frontend_parts.field += (uint32_t)(FRONTEND_CLOCK() - (t)))
#else
#define PART_START(t)
#define PART_ADD(field, t)
#endif

const size_t kSignals   = kFirstHalving + kOctaves; // the audio and every halving of it
const size_t kHalveTaps = 2 * kHalveReach + 1;
const float  kQuietest  = 1e-5f;  // librosa counts nothing as quieter than this
const float  kDepth     = 80.0f;  // and shows nothing more than this many decibels below the loudest value
// The quiet mark is 25 dB above the loudest value of the Pod's own input noise (0.0057), and music
// at line level reads 3 to 8, so a clip with music in it is untouched.
const float  kQuietMark = 0.1f;   // a clip quieter than this is measured against this
const float  kPeakFloor = -40.0f; // TuningOf counts no peak quieter than this many decibels

struct Frontend
{
    // Every signal's latest samples. Each sample is written twice, one window
    // apart, so that the latest window is always in one piece.
    float  rings[2 * kHighWindow + (kSignals - 1) * 2 * kOctaveWindow];
    size_t counts[kSignals]; // samples each signal has had in this clip
    size_t frames;           // frames in this clip
    size_t step;             // only every step-th frame is computed: 1 for all of them
    bool   compact;          // and stored one after another, frame f at place f / step
    bool   exact;            // every frame is computed all the same, for the loudest value, and only every step-th is stored
#ifdef FRONTEND_STREAM
    bool   stream;           // each frame kept goes straight into the network's stream (StartStreamClip)
#endif
    float *features;         // frames * kCqtBins: magnitudes while the clip runs, decibels once it is finished
    float  peak;             // the largest magnitude of any of the 288 bins of the frames computed so far
    float  re[kHighWindow / 2], im[kHighWindow / 2];                   // one FFT, in and out
    float  spectrum_re[kHighWindow / 2], spectrum_im[kHighWindow / 2]; // the FFT bins the filters read
};

// How many samples one frame of a signal reads, and where the signal's samples are kept.
inline size_t WindowOf(size_t s) { return s == 0 ? kHighWindow : kOctaveWindow; }
inline float *RingOf(Frontend &fe, size_t s) { return s == 0 ? fe.rings : fe.rings + 2 * kHighWindow + (s - 1) * 2 * kOctaveWindow; }

// A signal's latest window of samples, oldest first.
inline const float *Latest(Frontend &fe, size_t s) { return RingOf(fe, s) + (fe.counts[s] & (WindowOf(s) - 1)); }

// The FFT of n complex numbers, in place. n is a power of two, at most kTwiddles / 2.
inline void Fft(float *re, float *im, size_t n)
{
    // Step 1: put the numbers in bit-reversed order
    for(size_t i = 1, j = 0; i < n; i++)
    {
        size_t bit = n >> 1;
        for(; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if(i < j)
        {
            float t = re[i];
            re[i]   = re[j];
            re[j]   = t;
            t       = im[i];
            im[i]   = im[j];
            im[j]   = t;
        }
    }

    // Step 2: combine neighbours into pairs, pairs into fours, and so on
    for(size_t size = 2; size <= n; size *= 2)
    {
        size_t half = size / 2, step = kTwiddles / size;
        for(size_t k = 0; k < half; k++)
        {
            float wr = kCos[k * step], wi = -kSin[k * step];
            for(size_t a = k; a < n; a += size)
            {
                size_t b  = a + half;
                float  tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
                re[b]     = re[a] - tr;
                im[b]     = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
    }
}

// Bins first to last of the FFT of 2 * n real samples. re and im hold the FFT of
// n complex numbers made from them: the even samples as real parts and the odd
// ones as imaginary parts. That is half the work of an FFT of 2 * n numbers.
inline void RealBins(const float *re, const float *im, size_t n, size_t first, size_t last, float *out_re, float *out_im)
{
    size_t step = kTwiddles / (2 * n);
    for(size_t k = first; k <= last; k++)
    {
        size_t m  = (n - k) % n;
        float  c  = kCos[k * step], s = kSin[k * step];
        float  dr = 0.5f * (re[k] - re[m]), di = 0.5f * (im[k] + im[m]);
        out_re[k] = 0.5f * (re[k] + re[m]) + (c * di - s * dr);
        out_im[k] = 0.5f * (im[k] - im[m]) - (c * dr + s * di);
    }
}

// Stores one bin's magnitude and remembers the largest of all. An exact clip
// computes frames it does not store, only for the largest.
inline void Keep(Frontend &fe, size_t frame, size_t bin, float magnitude)
{
    fe.peak = fmaxf(fe.peak, magnitude);
    if(fe.exact && frame % fe.step != 0) return;
#ifdef FRONTEND_STREAM
    if(fe.stream)
    {
        // A row of the stream holds the kBins bins the model reads, from kFirstBin.
        // The others only count for the peak.
        if(bin >= kFirstBin && bin < kFirstBin + kBins) fe.features[(frame / fe.step) * kWidth + bin - kFirstBin] = magnitude;
        return;
    }
#endif
    fe.features[(fe.compact ? frame / fe.step : frame) * kCqtBins + bin] = magnitude;
}

// The window librosa puts on the audio for the top bins: 0.5 - 0.5 * cos(2 pi j / 1024).
// The cosine table holds half a turn, and the second half is the first with its sign changed.
inline float Hann(size_t j) { return j < kTwiddles / 2 ? 0.5f - 0.5f * kCos[j] : 0.5f + 0.5f * kCos[j - kTwiddles / 2]; }

// The top bins of one frame, from the latest 1024 samples of the audio. Each is a
// weighted sum of the magnitudes of some FFT bins.
inline void TopBins(Frontend &fe, size_t frame)
{
    const float *x = Latest(fe, 0);
    const size_t n = kHighWindow / 2;
    for(size_t i = 0; i < n; i++)
    {
        fe.re[i] = x[2 * i] * Hann(2 * i);
        fe.im[i] = x[2 * i + 1] * Hann(2 * i + 1);
    }
    PART_START(t);
    Fft(fe.re, fe.im, n);
    PART_ADD(fft, t);
    RealBins(fe.re, fe.im, n, kHighFirstFft, kHighLastFft, fe.spectrum_re, fe.spectrum_im);
    for(size_t k = kHighFirstFft; k <= kHighLastFft; k++) fe.spectrum_re[k] = sqrtf(fe.spectrum_re[k] * fe.spectrum_re[k] + fe.spectrum_im[k] * fe.spectrum_im[k]);
    for(size_t b = kLowBins; b < kCqtBins; b++)
    {
        const BinFilter &filter = kHighFilters[b - kLowBins];
        Keep(fe, frame, b, Dot(kHighWeights + filter.at, fe.spectrum_re + filter.first, filter.count));
    }
}

// One octave's bins of one frame, from the latest 512 samples of the signal that
// carries that octave. Each is the size of a weighted sum of complex FFT bins.
// Signal 1 carries the top octave: the last 36 of the low bins. Each signal below
// carries the 36 before, and the lowest carries whatever is left.
inline void OctaveBins(Frontend &fe, size_t s, size_t frame)
{
    const float *x = Latest(fe, s);
    const size_t n = kOctaveWindow / 2;
    for(size_t i = 0; i < n; i++)
    {
        fe.re[i] = x[2 * i];
        fe.im[i] = x[2 * i + 1];
    }
    PART_START(t);
    Fft(fe.re, fe.im, n);
    PART_ADD(fft, t);
    RealBins(fe.re, fe.im, n, kLowFirstFft, kLowLastFft, fe.spectrum_re, fe.spectrum_im);

    size_t end   = kLowBins - (s - kFirstHalving) * kOctaveBins;
    size_t begin = end > kOctaveBins ? end - kOctaveBins : 0;
    for(size_t b = begin; b < end; b++)
    {
        const BinFilter &filter = kLowFilters[b];
        const float     *wr = kLowWeightsRe + filter.at, *wi = kLowWeightsIm + filter.at;
        const float     *xr = fe.spectrum_re + filter.first, *xi = fe.spectrum_im + filter.first;
        float            re = Dot(wr, xr, filter.count) - Dot(wi, xi, filter.count);
        float            im = Dot(wr, xi, filter.count) + Dot(wi, xr, filter.count);
        Keep(fe, frame, b, sqrtf(re * re + im * im));
    }
}

// Gives one signal its next sample. Whenever the samples a frame reads are all
// there, that frame's bins are computed. And after every second sample, the
// signal below gets its next sample from the halving filter.
inline void Push(Frontend &fe, size_t s, float sample)
{
    const size_t window = WindowOf(s), hop_shift = 9 - s;
    float       *ring   = RingOf(fe, s);
    size_t       at     = fe.counts[s] & (window - 1);
    ring[at] = ring[at + window] = sample;
    size_t count                 = ++fe.counts[s];

    // Frame f is centred on sample f * hop, so it is complete half a window later.
    // Only every step-th frame is computed, unless the clip is exact.
    if(count >= window / 2 && ((count - window / 2) & ((size_t(1) << hop_shift) - 1)) == 0 && ((count - window / 2) >> hop_shift) < fe.frames)
    {
        size_t frame = (count - window / 2) >> hop_shift;
        if(frame % fe.step == 0 || fe.exact)
        {
            PART_START(t);
            if(s == 0)
                TopBins(fe, frame);
            else
                OctaveBins(fe, s, frame);
            PART_ADD(frames, t);
        }
    }

    // Sample m of the signal below is centred on sample 2 * m of this one and reads
    // kHalveReach samples to each side. The signal below ends where the clip ends.
    if(s + 1 < kSignals && count > kHalveReach && (count - kHalveReach - 1) % 2 == 0 && ((count - kHalveReach - 1) >> 1) < (fe.frames << (hop_shift - 1)))
    {
        PART_START(t);
        const float half = Dot(kHalve, Latest(fe, s) + window - kHalveTaps, kHalveTaps);
        PART_ADD(halving, t);
        Push(fe, s + 1, half);
    }
}

// Starts a clip of this many frames. features must hold frames * kCqtBins floats.
// The clip is frames * kHop samples long.
// With a step above 1 only frames 0, step, 2 * step, ... are computed, which saves
// most of the work, and the others read as silence. The clip's loudest value is then
// the loudest of the frames computed. That is not always the loudest of all frames,
// so a few chords change.
// Compact, only the frames computed are stored, one after another: features must
// then hold FramesKept(frames, step) * kCqtBins floats.
// Exact, every frame is computed and only frames 0, step, 2 * step, ... are stored:
// they are the same bytes a step of 1 gives them, and the work is not less.
inline void StartClip(Frontend &fe, float *features, size_t frames, size_t step = 1, bool compact = false, bool exact = false)
{
    memset(fe.rings, 0, sizeof(fe.rings));
    memset(fe.counts, 0, sizeof(fe.counts));
    fe.frames   = frames;
    fe.step     = step;
    fe.compact  = compact;
    fe.exact    = exact;
    fe.features = features;
    fe.peak     = 0.0f;
#ifdef FRONTEND_STREAM
    fe.stream = false;
#endif
#ifdef FRONTEND_PARTS
    frontend_parts = FrontendParts{};
#endif
}

#ifdef FRONTEND_STREAM
// Starts a clip whose frames kept go straight into the network's stream: frame f * step into row f
// of kWidth numbers, the kBins bins the model reads from kFirstBin, and FinishClip leaves each row in
// decibels with zeros after, as LoadFeatures would. The other bins still count for the clip's loudest
// value. Only every step-th frame is kept. Exact has every frame computed all the same, as StartClip's
// exact does.
inline void StartStreamClip(Frontend &fe, float *stream, size_t frames, size_t step, bool exact)
{
    StartClip(fe, stream, frames, step, true, exact);
    fe.stream = true;
}
#endif

// Takes the clip's next samples, as 16-bit whole numbers. Samples past the end of the clip are ignored.
inline void PushAudio(Frontend &fe, const int16_t *samples, size_t count)
{
    for(size_t i = 0; i < count && fe.counts[0] < fe.frames * kHop; i++) Push(fe, 0, (float)samples[i] * (1.0f / 32768.0f));
}

// A sample between -1 and 1 as the 16-bit whole number that PushAudio takes. Anything
// louder is cut off at the ends of that range. Recorded sound goes through this, so
// a clip's spectrogram depends only on 16-bit samples that can be kept and compared.
inline int16_t Sample16(float sample)
{
    float scaled = sample * 32768.0f;
    if(scaled >= 32767.0f) return 32767;
    if(scaled <= -32768.0f) return -32768;
    return (int16_t)(scaled + (scaled >= 0.0f ? 0.5f : -0.5f));
}

// How many frames of a clip a model that reads every step-th frame reads.
inline size_t FramesKept(size_t frames, size_t step) { return (frames + step - 1) / step; }

// Turns the codec's 48,000 samples a second into the 22,050 the front end expects.
struct Resampler
{
    float    recent[2 * kCodecTaps]; // the latest input samples, each written twice so that they are always in one piece
    size_t   count;                  // input samples so far
    size_t   due;                    // the input sample that completes the next output sample
    uint32_t row;                    // and the row of kCodecFilters that output sample uses
};

// Starts over, as if silence had come before.
inline void StartResampler(Resampler &r)
{
    memset(r.recent, 0, sizeof(r.recent));
    r.count = r.due = 0;
    r.row           = 0;
}

// Takes one sample from the codec. Returns true when that completes an output sample, which is then
// put in *out. Output sample m falls on input sample m * 320 / 147, so from one output to the next the
// input moves on by 2 samples and 26/147 of a sample.
inline bool Resample(Resampler &r, float in, float *out)
{
    size_t at    = r.count % kCodecTaps;
    r.recent[at] = r.recent[at + kCodecTaps] = in;
    if(r.count++ != r.due) return false;
    *out = Dot(kCodecFilters + r.row * kCodecTaps, r.recent + r.count % kCodecTaps, kCodecTaps);
    r.due += kCodecDown / kCodecUp;
    r.row += kCodecDown % kCodecUp;
    if(r.row >= kCodecUp)
    {
        r.row -= kCodecUp;
        r.due++;
    }
    return true;
}

// 20 * log10(x), for x above 0.
inline float Decibels(float x) { return 8.68588964f * LogOf(x); }

// How a clip's music is tuned against the bins, to the nearest bin: +1 when it is a third
// of a semitone sharp, -1 when it is that flat, 0 when it is in tune. A model that then
// reads its input starting that many bins higher or lower sees the music in tune.
//
// The bins are 3 to the semitone and bin 0 is a note of the A = 440 Hz scale. So music in
// tune has its peaks in bins 0, 3, 6, ..., sharp music in bins 1, 4, 7, ..., and flat
// music in bins 2, 5, 8, ... This counts the peaks of every frame by kind of bin, and the
// kind with the most says how the clip is tuned. A peak is a bin louder than the one below,
// at least as loud as the one above, and above kPeakFloor. Counting whole numbers keeps the
// board and the laptop the same without any care about rounding.
//
// features holds finished frames (decibels), all kCqtBins of each, `stride` floats apart.
inline int TuningOf(const float *features, size_t frames, size_t stride)
{
    uint32_t peaks[3] = {0, 0, 0};
    for(size_t t = 0; t < frames; t++)
    {
        const float *frame = features + t * stride;
        for(size_t b = 1; b + 1 < kCqtBins; b++)
            if(frame[b] > kPeakFloor && frame[b] > frame[b - 1] && frame[b] >= frame[b + 1]) peaks[b % 3]++;
    }
    if(peaks[1] > peaks[0] && peaks[1] >= peaks[2]) return 1;
    if(peaks[2] > peaks[0] && peaks[2] > peaks[1]) return -1;
    return 0;
}

// Ends the clip: the spectrogram becomes decibels below the clip's loudest value.
inline void FinishClip(Frontend &fe)
{
    // Step 1: let silence follow the clip until every frame is complete. Signal by
    // signal from the top: a signal is done once its last frame is out and the
    // signal below has all its samples.
    for(size_t s = 0; s < kSignals && fe.frames > 0; s++)
    {
        size_t last_frame_at = (fe.frames - 1) * (kHop >> s) + WindowOf(s) / 2;
        while(fe.counts[s] < last_frame_at || (s + 1 < kSignals && fe.counts[s + 1] < fe.frames * (kHop >> (s + 1)))) Push(fe, s, 0.0f);
    }

    // Step 2: decibels, as librosa's amplitude_to_db gives them with the loudest value as the
    // reference, or the quiet mark if the clip never gets that loud. A frame that was not computed
    // reads as silence.
    float reference = Decibels(fmaxf(fe.peak, kQuietMark));
#ifdef FRONTEND_STREAM
    if(fe.stream)
    {
        // Each row of the stream as LoadFeatures leaves it: the kBins bins in decibels, then zeros
        for(size_t t = 0; t < fe.frames; t += fe.step)
        {
            float *row = fe.features + (t / fe.step) * kWidth;
            for(size_t b = 0; b < kBins; b++) row[b] = fmaxf(Decibels(fmaxf(row[b], kQuietest)) - reference, -kDepth);
            for(size_t b = kBins; b < kWidth; b++) row[b] = 0.0f;
        }
        return;
    }
#endif
    for(size_t t = 0; t < fe.frames; t++)
    {
        if(fe.compact && t % fe.step != 0) continue;
        float *frame = fe.features + (fe.compact ? t / fe.step : t) * kCqtBins;
        if(t % fe.step != 0)
            for(size_t b = 0; b < kCqtBins; b++) frame[b] = -kDepth;
        else
            for(size_t b = 0; b < kCqtBins; b++) frame[b] = fmaxf(Decibels(fmaxf(frame[b], kQuietest)) - reference, -kDepth);
    }
}
