// Runs the board's network and decoder over one whole recording on the laptop, in clips as on the board.
// Writes the chords as a .lab file and prints how long the network and the decoder took, then
// fingerprints of the numbers at each stage (of the last clip, for the stages inside the network), which
// tools/board/board_check.py compares with the board's. tools/score/evaluate.py, tools/board/board_check.py,
// tools/board/cable_check.py and the app compile and run this.
//
//   run_clips <data.bin> <features: raw floats, 288 per frame> <frames per clip> <out.lab> [margin frames]
//             [pool] [float or 16] [shifts] [follow tuning: 0 or 1] [decode: recording or clip]
//             [log-probabilities out, or -] [change: -5 to 5] [seventh: -5 to 5]
//
// The features file holds all 288 bins of every frame, as the front end gives them. A model made for a
// slower frame rate (tools/make_models/prune.py --every) says so in its model file: the network then reads every N-th
// frame of each clip, and each of its answers stands for N frames.
//   margin frames   the network also sees that many frames before and after each clip, and only the
//                   clip's own scores are kept
//   pool            how many frames read share one attention key (see RunModel). The board uses 4
//   16              attention's products run on 16-bit whole numbers (AddAttention16)
//   shifts          above 1, the network runs that many times on each clip, on the input slid by 0, -1,
//                   +1, -2, ... semitones, and the runs' answers are turned back and averaged before
//                   decoding (see decoder.h)
//   follow tuning   1: the input starts a bin higher or lower when the clip's music is tuned that way
//                   (TuningOf in frontend.h), and a last line "tuning" says what was found for each clip
//   decode          clip: the decoder runs over each clip by itself, its first frame always "no chord", as
//                   the board does when it is given a recording one clip at a time. Otherwise it runs
//                   once over the whole recording.
//   log-probabilities out   the log-probabilities the decoder reads are also written to that file, 100
//                   raw floats per frame read. A - writes none
//   change, seventh the decoder's two settings, as positions of the Pod's two knobs
//                   (firmware/common/chord_knobs.h): how readily the chord changes, and how readily a
//                   seventh is named. 0 and 0, the middle, if not given: the decoder as every clip has it
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../../firmware/common/chord_knobs.h"
#include "../../firmware/common/chordformer.h"
#include "../../firmware/common/data_file.h"
#include "../../firmware/common/decoder.h"
#include "../../firmware/common/frontend.h"

const double kSecondsPerFrame = 512.0 / 22050.0;

// Reads a whole file into memory that starts on a 4-byte boundary.
std::vector<uint32_t> ReadFile(const char *path)
{
    FILE *file = fopen(path, "rb");
    if(!file)
    {
        fprintf(stderr, "cannot open %s\n", path);
        exit(1);
    }
    fseek(file, 0, SEEK_END);
    size_t bytes = ftell(file);
    fseek(file, 0, SEEK_SET);
    std::vector<uint32_t> data((bytes + 3) / 4);
    if(fread(data.data(), 1, bytes, file) != bytes) exit(1);
    fclose(file);
    return data;
}

// Milliseconds on a clock that only moves forward, for timing.
double NowMs()
{
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv)
{
    if(argc < 5 || argc > 14)
    {
        fprintf(stderr, "usage: run_clips <data.bin> <features> <frames per clip> <out.lab> [margin frames] [pool] [float or 16] [shifts] [follow tuning: 0 or 1] [decode: recording or clip] [log-probabilities out, or -] [change: -5 to 5] [seventh: -5 to 5]\n");
        return 1;
    }

    // Step 1: load the model, the chord table and the recording's spectrogram
    std::vector<uint32_t> data_file    = ReadFile(argv[1]);
    std::vector<uint32_t> feature_file = ReadFile(argv[2]);
    size_t                clip_frames  = atoi(argv[3]);
    size_t                margin       = argc > 5 ? atoi(argv[5]) : 0;
    size_t                pool         = argc > 6 ? atoi(argv[6]) : 1;
    bool                  whole        = argc > 7 && strcmp(argv[7], "16") == 0;
    size_t                shifts       = argc > 8 ? atoi(argv[8]) : 1;
    bool                  tuned        = argc > 9 && atoi(argv[9]) == 1;
    bool                  by_clip      = argc > 10 && strcmp(argv[10], "clip") == 0;
    int                   change       = argc > 12 ? atoi(argv[12]) : 0;
    int                   seventh      = argc > 13 ? atoi(argv[13]) : 0;
    if(clip_frames == 0 || pool == 0 || shifts == 0 || shifts > kMaxShifts) return 1;
    if(change < -kKnobSteps || change > kKnobSteps || seventh < -kKnobSteps || seventh > kKnobSteps) return 1;
    DataFile              data;
    Model                 model;
    std::vector<float>    widened(2 * data_file.size()); // room for a "TCH" model's floats: at most two 16-bit floats a word of the file
    if(!OpenData((const uint8_t *)data_file.data(), &data) || !LoadModel(data.model, &model, widened.data(), widened.size()))
    {
        fprintf(stderr, "%s is not what this code expects\n", argv[1]);
        return 1;
    }
    ChordTable   table    = LoadChords(data.chords);
    const float *features = (const float *)feature_file.data();
    size_t       frames   = feature_file.size() / kCqtBins;
    size_t       step     = data.step;
    if(step > 1 && margin > 0)
    {
        fprintf(stderr, "margins are not there for a model that reads every %zu-th frame\n", step);
        return 1;
    }

    // Step 2: run the network clip by clip, on every step-th frame of the clip. The last clip is whatever
    // is left. Each run covers the clip and its margins, and the clip's own scores are kept. `at` remembers
    // which frame of the recording each frame read is. With several shifts each clip is run
    // once for each: the model's 252 bins are read 3 bins higher or lower for every semitone, and the
    // probabilities, turned back, add up in `summed`. A clip's tuning is measured on the frames of its own
    // that the model reads.
    size_t              longest = clip_frames + 2 * margin < frames ? clip_frames + 2 * margin : frames;
    size_t              room    = (longest + step - 1) / step;
    std::vector<float>  large(LargeFloats(room)), fast(FastFloats(room));
    std::vector<float>  picked(room * kBins), window(room * kScores), scores, summed;
    std::vector<size_t> at, counts; // counts: how many frames the model read of each clip
    std::vector<int>    tunings;
    uint32_t            prints[kBlocks] = {};
    double              started         = NowMs();
    for(size_t first = 0; first < frames; first += clip_frames)
    {
        size_t n     = frames - first < clip_frames ? frames - first : clip_frames;
        size_t start = first < margin ? 0 : first - margin;
        size_t end   = first + n + margin < frames ? first + n + margin : frames;
        size_t count = (end - start + step - 1) / step, own = (n + step - 1) / step, before = scores.size();
        scores.resize(before + own * kScores);
        if(shifts > 1) summed.resize(before + own * kScores, 0.0f);
        int tuning = tuned ? TuningOf(features + first * kCqtBins, own, step * kCqtBins) : 0;
        tunings.push_back(tuning);
        for(size_t run = 0; run < shifts; run++)
        {
            size_t bin = (size_t)((int)kFirstBin + tuning + (int)kBinsToSemitone * ShiftOf(run));
            for(size_t j = 0; j < count; j++) memcpy(picked.data() + j * kBins, features + (start + j * step) * kCqtBins + bin, kBins * sizeof(float));
            RunModel(model, picked.data(), count, window.data(), large.data(), fast.data(), pool, nullptr, nullptr, prints, whole);
            memcpy(scores.data() + before, window.data() + (first - start) * kScores, own * kScores * sizeof(float));
            if(shifts > 1) AddTurnedBack(scores.data() + before, own, table.head_sizes, ShiftOf(run), summed.data() + before);
        }
        for(size_t j = 0; j < own; j++) at.push_back(first + j * step);
        counts.push_back(own);
    }
    double network_ms = NowMs() - started;

    // Step 3: decode the whole recording at once, or each clip by itself
    size_t                total = at.size();
    std::vector<uint16_t> back(total * table.count), picks(total);
    uint32_t              scores_print = Fingerprint(scores.data(), total * kScores * sizeof(float));
    started                            = NowMs();
    if(shifts > 1)
    {
        MeanToLogProbabilities(summed.data(), total, shifts);
        scores = summed;
    }
    else
        ToLogProbabilities(scores.data(), total, table.head_sizes);
    if(by_clip)
        for(size_t clip = 0, first = 0; clip < counts.size(); first += counts[clip++])
            DecodeChords(table, scores.data() + first * kScores, counts[clip], back.data(), picks.data() + first, PenaltyAt(change) / step, BonusAt(seventh));
    else
        DecodeChords(table, scores.data(), total, back.data(), picks.data(), PenaltyAt(change) / step, BonusAt(seventh));
    printf("network %.1f ms  decoder %.1f ms\n", network_ms, NowMs() - started);
    if(argc > 11 && strcmp(argv[11], "-") != 0)
    {
        FILE *kept = fopen(argv[11], "wb");
        if(!kept || fwrite(scores.data(), sizeof(float), scores.size(), kept) != scores.size()) return 1;
        fclose(kept);
    }
    printf("prints");
    for(size_t i = 0; i < kBlocks; i++) printf(" %08x", (unsigned)prints[i]);
    printf(" %08x %08x %08x\n", (unsigned)scores_print, (unsigned)Fingerprint(scores.data(), total * kScores * sizeof(float)),
           (unsigned)Fingerprint(picks.data(), total * sizeof(uint16_t)));

    // Step 4: write the chords as segments: start, end, name. A segment ends where the next one's first
    // frame begins.
    FILE *out = fopen(argv[4], "w");
    if(!out) return 1;
    for(size_t first = 0; first < total; first = SegmentEnd(picks.data(), total, first))
    {
        size_t end = SegmentEnd(picks.data(), total, first);
        fprintf(out, "%.3f\t%.3f\t%s\n", at[first] * kSecondsPerFrame, (end < total ? at[end] : frames) * kSecondsPerFrame, table.chords[picks[first]].name);
    }
    fclose(out);

    // Step 5: what was found for each clip's tuning, in bins
    if(tuned)
    {
        printf("tuning");
        for(int tuning : tunings) printf(" %d", tuning);
        printf("\n");
    }
    return 0;
}
