// Checks the 256 KB program's network and decoder (firmware/common/tiny_ram.h) against the main program's on
// the laptop: every clip of a recording through RunModel and DecodeChords, as firmware/chordformer runs
// them, and through RunModelIntoDecoder and the streaming decoder, as firmware/chordformer_256k runs them.
// For each clip the stream's fingerprint after each block, the scores', the log-probabilities' and the
// chords' must be the same, and so must every chord. Prints how many clips agree and the most of the arena
// any clip used. With an arena size, the 256 KB way gets that many floats, as the board's build does
// (TINY_ARENA_FLOATS): a model that needs more is reported as an arena overflow on every clip.
//
//   tiny_check <data.bin> <features: raw floats, 288 per frame, every frame> <frames per clip> [pool] [arena floats]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../../firmware/common/chordformer.h"
#include "../../firmware/common/data_file.h"
#include "../../firmware/common/decoder.h"
#include "../../firmware/common/frontend_tables.h"
#include "../../firmware/common/tiny_ram.h"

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

int main(int argc, char **argv)
{
    if(argc < 4 || argc > 6)
    {
        fprintf(stderr, "usage: tiny_check <data.bin> <features> <frames per clip> [pool] [arena floats]\n");
        return 1;
    }
    std::vector<uint32_t> data_file    = ReadFile(argv[1]);
    std::vector<uint32_t> feature_file = ReadFile(argv[2]);
    size_t                clip_frames  = atoi(argv[3]);
    size_t                pool         = argc > 4 ? atoi(argv[4]) : 4;
    DataFile              data;
    Model                 model;
    std::vector<float>    widened(2 * data_file.size());
    if(clip_frames == 0 || pool == 0 || !OpenData((const uint8_t *)data_file.data(), &data) || !LoadModel(data.model, &model, widened.data(), widened.size()))
    {
        fprintf(stderr, "%s is not what this code expects\n", argv[1]);
        return 1;
    }
    ChordTable   table    = LoadChords(data.chords);
    const float *features = (const float *)feature_file.data();
    size_t       frames   = feature_file.size() / kCqtBins, step = data.step;
    size_t       room     = (clip_frames + step - 1) / step;

    std::vector<float>    large(LargeFloats(room)), fast(FastFloats(Keys(room, pool))), picked(room * kBins), scores(room * kScores);
    std::vector<float>    stream(room * kWidth), arena_floats(argc > 5 ? atoi(argv[5]) : 4 * 1024 * 1024); // 16 MB unless a size is given: more than any model needs
    std::vector<uint16_t> back(room * table.count), picks(room), picks_tiny(room);
    std::vector<uint8_t>  back_bits(BackBytes(room, table.count));
    size_t                clips = 0, agree = 0, frames_agree = 0, frames_all = 0, peak = 0;
    for(size_t first = 0; first < frames; first += clip_frames)
    {
        size_t n = frames - first < clip_frames ? frames - first : clip_frames, count = (n + step - 1) / step;

        // The main program's way: the 252 bins the model reads into `picked`, RunModel, then the decoder over the clip
        for(size_t j = 0; j < count; j++) memcpy(picked.data() + j * kBins, features + (first + j * step) * kCqtBins + kFirstBin, kBins * sizeof(float));
        uint32_t prints[kBlocks] = {};
        RunModel(model, picked.data(), count, scores.data(), large.data(), fast.data(), pool, nullptr, nullptr, prints, true);
        uint32_t scores_print = Fingerprint(scores.data(), count * kScores * sizeof(float));
        ToLogProbabilities(scores.data(), count, table.head_sizes);
        uint32_t log_print = Fingerprint(scores.data(), count * kScores * sizeof(float));
        DecodeChords(table, scores.data(), count, back.data(), picks.data(), kChangePenalty / step);
        uint32_t picks_print = Fingerprint(picks.data(), count * sizeof(uint16_t));

        // The 256 KB way: the stream as LoadFeatures leaves it (the front end writes it so on the board), the
        // network with its arena, and each frame's scores straight into the streaming decoder
        for(size_t j = 0; j < count; j++)
        {
            memcpy(stream.data() + j * kWidth, picked.data() + j * kBins, kBins * sizeof(float));
            for(size_t c = kBins; c < kWidth; c++) stream[j * kWidth + c] = 0.0f;
        }
        Arena         arena = MakeArena(arena_floats.data(), arena_floats.size());
        StreamDecoder decoder;
        ScorePrints   score_prints;
        uint32_t      prints_tiny[kBlocks] = {};
        StartDecoder(decoder, table, back_bits.data(), kChangePenalty / step);
        RunModelIntoDecoder(arena, model, stream.data(), count, pool, decoder, score_prints, nullptr, nullptr, prints_tiny);
        if(!arena.overflow) FinishDecoder(decoder, picks_tiny.data()); // after an overflow the decoder has not seen every frame
        uint32_t picks_tiny_print = Fingerprint(picks_tiny.data(), count * sizeof(uint16_t));
        if(arena.peak > peak) peak = arena.peak;

        bool same = !arena.overflow && memcmp(prints, prints_tiny, sizeof(prints)) == 0 && scores_print == score_prints.scores &&
                    log_print == score_prints.probabilities && picks_print == picks_tiny_print;
        for(size_t j = 0; j < count; j++) frames_agree += picks[j] == picks_tiny[j];
        frames_all += count;
        agree += same;
        clips++;
        if(!same && clips - agree <= 3)
            printf("clip %zu differs: blocks %08x/%08x ... scores %08x/%08x log %08x/%08x picks %08x/%08x%s\n", clips - 1, prints[0], prints_tiny[0],
                   scores_print, score_prints.scores, log_print, score_prints.probabilities, picks_print, picks_tiny_print, arena.overflow ? " (arena overflow)" : "");
    }
    printf("%zu of %zu clips the same in every fingerprint; chords the same on %zu of %zu frames; arena peak %zu floats (%.1f KB)\n", agree, clips,
           frames_agree, frames_all, peak, peak * 4 / 1024.0);
    return agree == clips ? 0 : 2;
}
