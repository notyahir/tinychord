"""Write the tables the board's audio front end reads, as firmware/common/frontend_tables.h.

  $PY -I tools/make_models/export_frontend.py        from the repo root (librosa 0.9.2 is what the thesis repo uses)

The front end (firmware/common/frontend.h) turns audio into ChordFormer's spectrogram the way librosa's
hybrid_cqt does it for the thesis repo: 288 bins, 36 to the octave, from F#0, one frame every 512 samples of
22,050 Hz audio. librosa computes those bins in two ways, and this tool takes the numbers for both from
librosa itself:
  the top bins      one 1024-point FFT of the audio, magnitudes, and each bin a weighted sum of FFT bins
  the other bins    an octave at a time from the top. Each octave is a 512-point FFT of audio whose sample
                    rate has been halved once more than for the octave above, and each bin a weighted sum of
                    complex FFT bins.
Halving the rate is one fixed filter (librosa's "kaiser_fast"), read off librosa by halving a single 1.

Not here: librosa can estimate how far a recording is tuned from A440 and shift every bin by that much. That
needs the whole recording before the first bin can be computed. These tables are for no shift.

One more table is not librosa's. The board's codec delivers 48,000 samples a second, and 22,050 is 147/320 of
that, so the board resamples with a filter in 147 versions, one for each place an output sample can fall
between two input samples. It keeps everything below 6 kHz, which is all the 288 bins hear, and removes
everything above 16 kHz, which is what would fold back below 6 kHz at the new rate.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # leave the thesis repo and the model folder untouched
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # tools/, for its other folders: -I leaves it off the path

import librosa
import librosa.core.constantq as constantq
import numpy as np

from score.evaluate import FIRST_BIN, HOP, REPO, SAMPLE_RATE

BINS, BINS_PER_OCTAVE, LOWEST_NOTE = 288, 36, "F#0"  # what ChordFormer's CQTV2 asks hybrid_cqt for
CODEC_RATE, CODEC_TAPS = 48000, 24  # the codec's sample rate, and how many input samples each resampled sample is made from
SPARSITY = 0.01  # librosa drops the smallest weights of a bin, up to this share of their sum
TWIDDLES = 1024  # the largest FFT the front end takes
filters_over_fft_bins = vars(constantq)["__vqt_filter_fft"]  # librosa's own builder: a set of CQT filters, each a row over FFT bins


# The filter librosa applies to halve a sample rate, with the gain of sqrt(2) it adds:
# out[m] = sum over j of taps[j + reach] * in[2 * m + j].
# Read off librosa by halving a single 1 at an even and at an odd position.
def halving_taps():
    taps = {}
    for position in (400, 401):
        impulse = np.zeros(800)
        impulse[position] = 1.0
        for m, value in enumerate(librosa.resample(impulse, orig_sr=2, target_sr=1, res_type="kaiser_fast", scale=True)):
            if value != 0: taps[position - 2 * m] = value
    reach = max(abs(j) for j in taps)
    return np.array([taps.get(j, 0.0) for j in range(-reach, reach + 1)])


# The filters that resample the codec's audio: one row for each place an output sample can fall between two
# input samples, to be multiplied with the latest input samples, oldest first. They are slices of one low-pass
# filter designed at 147 times the codec's rate, cutting off half way between 6 and 16 kHz, 80 dB down beyond.
def resampling_taps():
    from scipy import signal
    up = SAMPLE_RATE // np.gcd(SAMPLE_RATE, CODEC_RATE)
    long_filter = up * signal.firwin(up * CODEC_TAPS, 11000, window=("kaiser", 7.857), fs=CODEC_RATE * up)
    return long_filter.reshape(CODEC_TAPS, up).T[:, ::-1]


# Each row of a filter matrix as (first FFT bin, count, the weights from the first to the last
# one that is not zero).
def runs_of(rows):
    runs = []
    for row in rows:
        used = np.flatnonzero(row)
        runs.append((used[0], used[-1] - used[0] + 1, row[used[0]:used[-1] + 1]))
    return runs


# A float the way C wants it: nine digits, and a decimal point even on a whole number.
def c_float(value):
    text = f"{value:.9g}"
    return text + ("" if "." in text or "e" in text else ".0") + "f"


# A C array of floats, eight to a line.
def float_array(name, values):
    lines = [", ".join(c_float(value) for value in values[i:i + 8]) for i in range(0, len(values), 8)]
    return f"TABLE float {name}[{len(values)}] = {{\n    " + ",\n    ".join(lines) + "};\n"


# The C table that says where each bin's weights are: {first FFT bin, count, index of its first weight}.
def filter_table(name, runs):
    starts = np.cumsum([0] + [count for _, count, _ in runs])
    rows = [f"{{{first}, {count}, {start}}}" for (first, count, _), start in zip(runs, starts)]
    return f"TABLE BinFilter {name}[{len(runs)}] = {{\n    " + ",\n    ".join(", ".join(rows[i:i + 6]) for i in range(0, len(rows), 6)) + "};\n"


if __name__ == "__main__":
    # Step 1: the 288 bin frequencies and filter lengths, and which bins hybrid_cqt takes from the
    # audio's own FFT
    freqs = librosa.cqt_frequencies(BINS, fmin=librosa.note_to_hz(LOWEST_NOTE), bins_per_octave=BINS_PER_OCTAVE)
    alpha = vars(constantq)["__bpo_to_alpha"](BINS_PER_OCTAVE)
    lengths, _ = librosa.filters.wavelet_lengths(freqs=freqs, sr=SAMPLE_RATE, filter_scale=1, window="hann", alpha=alpha)
    high = 2.0 ** np.ceil(np.log2(lengths)) < 2 * HOP
    low_bins = int(BINS - high.sum())

    # Step 2: the top bins. librosa takes the magnitude of the filters and of the FFT, and divides
    # by sqrt(FFT size).
    basis, high_window, _ = filters_over_fft_bins(SAMPLE_RATE, freqs[high], 1, 1, SPARSITY, hop_length=HOP, window="hann", dtype=np.complex64, alpha=alpha)
    high_runs = runs_of(np.abs(basis.toarray()) / np.sqrt(high_window))

    # Step 3: the other bins. librosa first halves the sample rate as often as the highest of them
    # allows (once, here), which this checks with librosa's own rule, then takes an octave, halves
    # again, and so on down.
    low, octaves = freqs[:low_bins], int(np.ceil(low_bins / BINS_PER_OCTAVE))
    _, cutoff = librosa.filters.wavelet_lengths(freqs=low, sr=SAMPLE_RATE, window="hann", filter_scale=1, gamma=0, alpha=alpha)
    if cutoff >= librosa.core.audio.BW_FASTEST * SAMPLE_RATE / 2: sys.exit("librosa would not use its fast resampling for these bins, and the front end assumes it does")
    early = vars(constantq)["__early_downsample_count"](SAMPLE_RATE / 2, cutoff, HOP, octaves)
    rate = SAMPLE_RATE / 2 ** early
    lengths_at_rate, _ = librosa.filters.wavelet_lengths(freqs=low, sr=rate, window="hann", filter_scale=1, gamma=0, alpha=alpha)
    low_runs, octave_windows = [None] * low_bins, set()
    for octave in range(octaves):
        # The slice librosa takes: the top 36 bins not yet done. The last octave is whatever is left.
        chosen = np.arange(low_bins)[slice(-BINS_PER_OCTAVE * (octave + 1), -BINS_PER_OCTAVE * octave if octave else None)]
        basis, window, _ = filters_over_fft_bins(rate / 2 ** octave, low[chosen], 1, 1, SPARSITY, window="hann", gamma=0, dtype=np.complex64, alpha=alpha)
        rows = basis.toarray() * np.sqrt(2 ** octave) / np.sqrt(lengths_at_rate[chosen])[:, None]
        octave_windows.add(window)
        for bin_, run in zip(chosen, runs_of(rows)): low_runs[bin_] = run
    if len(octave_windows) != 1: sys.exit(f"the octaves want FFTs of different sizes: {sorted(octave_windows)}")
    octave_window = octave_windows.pop()

    # Step 4: the halving filter, the FFT's sines and cosines, and the filters that resample the codec's audio
    taps = halving_taps()
    angles = 2 * np.pi * np.arange(TWIDDLES // 2) / TWIDDLES
    codec = resampling_taps()
    up, down = codec.shape[0], CODEC_RATE // np.gcd(SAMPLE_RATE, CODEC_RATE)

    # Step 5: write the header
    low_weights = np.concatenate([weights for _, _, weights in low_runs])
    text = f"""#pragma once
#include <cstddef>
#include <cstdint>

// Tables for the audio front end in frontend.h, taken from librosa {librosa.__version__}.
// Written by tools/make_models/export_frontend.py. Do not edit: run that tool again.

const size_t kAudioRate    = {SAMPLE_RATE};  // samples per second the front end expects
const size_t kHop          = {HOP};  // samples from one frame to the next
const size_t kCqtBins      = {BINS};  // bins librosa computes. The loudest of all of them is the 0 dB mark.
const size_t kFirstBin     = {FIRST_BIN};  // the first bin the model reads
const size_t kLowBins      = {low_bins};  // bins computed an octave at a time, from halved audio
const size_t kOctaves      = {octaves};
const size_t kOctaveBins   = {BINS_PER_OCTAVE};
const size_t kOctaveWindow = {octave_window};  // samples in each octave's FFT
const size_t kFirstHalving = {early};  // how many times the audio is halved before the top octave
const size_t kHighWindow   = {high_window};  // samples in the FFT the top bins come from
const size_t kHighFirstFft = {min(first for first, _, _ in high_runs)}, kHighLastFft = {max(first + count - 1 for first, count, _ in high_runs)};  // the FFT bins the top bins read
const size_t kLowFirstFft  = {min(first for first, _, _ in low_runs)}, kLowLastFft = {max(first + count - 1 for first, count, _ in low_runs)};  // and the ones the other bins read

// The tables below are read for every frame. A const table stays in the board's QSPI flash,
// which is slow to read, so the firmware asks for them to be kept in RAM (TABLES_IN_RAM in its Makefile).
// With TABLES_IN_RAM the compiler still leaves the tables nothing writes to, and that are only indexed,
// in the flash: kCos, kSin, kLowFilters and kHighFilters, 6,400 bytes. TABLES_ALL_IN_RAM puts every
// table in RAM on the board, which made firmware/chordformer's front end about 20% faster. The 256 KB
// program has no room for it.
#if defined(TABLES_ALL_IN_RAM) && defined(__arm__)
#define TABLE __attribute__((section(".data"))) static
#elif defined(TABLES_IN_RAM) || defined(TABLES_ALL_IN_RAM)
#define TABLE static
#else
#define TABLE static const
#endif

// Halving a sample rate: out[m] = sum over j of kHalve[j + kHalveReach] * in[2 * m + j].
const size_t kHalveReach = {len(taps) // 2};
{float_array("kHalve", taps)}
// Resampling the codec's {CODEC_RATE} samples a second to {SAMPLE_RATE}, which is {up}/{down} of it. Output sample m falls on
// input sample m * {down} / {up}: the whole part says which input sample is the newest it reads, and the remainder
// (0 to {up - 1}) picks the row of kCodecTaps to multiply with the latest {CODEC_TAPS} input samples, oldest first.
const size_t kCodecRate = {CODEC_RATE}, kCodecUp = {up}, kCodecDown = {down}, kCodecTaps = {CODEC_TAPS};
{float_array("kCodecFilters", codec.reshape(-1))}
// cos and sin of 2 * pi * k / {TWIDDLES}, for the FFT.
const size_t kTwiddles = {TWIDDLES};
{float_array("kCos", np.cos(angles))}
{float_array("kSin", np.sin(angles))}
// One bin as a weighted sum over a run of FFT bins: `count` of them from `first`, with weights from index `at`.
struct BinFilter
{{
    uint16_t first, count;
    uint32_t at;
}};

// The top bins, bin {low_bins} first. They weigh the magnitudes of the audio's own FFT.
{filter_table("kHighFilters", high_runs)}
{float_array("kHighWeights", np.concatenate([weights for _, _, weights in high_runs]))}
// The other bins, bin 0 first. They weigh the complex FFT of their octave's audio.
{filter_table("kLowFilters", low_runs)}
{float_array("kLowWeightsRe", low_weights.real)}
{float_array("kLowWeightsIm", low_weights.imag)}"""
    out = REPO / "firmware/common/frontend_tables.h"
    out.write_text(text)

    # Step 6: say what was written
    print(f"librosa {librosa.__version__}: {BINS} bins, {high.sum()} from a {high_window}-point FFT of the audio, {low_bins} in {octaves} octaves of {octave_window}-point FFTs after {early} halving")
    print(f"halving filter: {len(taps)} taps, sum {taps.sum():.6f}")
    for name, runs in (("top bins", high_runs), ("other bins", low_runs)):
        counts = [count for _, count, _ in runs]
        print(f"{name}: {len(runs)} filters, {min(counts)} to {max(counts)} FFT bins each, {sum(counts)} weights, FFT bins {min(first for first, _, _ in runs)} to {max(first + count - 1 for first, count, _ in runs)}")
    print(f"codec filters: {up} rows of {CODEC_TAPS} taps for {CODEC_RATE} to {SAMPLE_RATE} Hz, row sums {codec.sum(axis=1).min():.5f} to {codec.sum(axis=1).max():.5f}")
    print(f"wrote {out.relative_to(REPO)}, {len(text) / 1024:.0f} KB of text")
