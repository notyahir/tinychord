// The layer timing on the laptop: the same layers, cut to the same rows, multiplied by the same input as
// the board's "tinychord:bench" (see firmware/common/layer_bench.h). Prints one line per layer with the
// laptop's time for one pass of four frames and the output's fingerprint, which must equal the board's.
// Then one line per kind of layer with the multiplies one frame takes in all the network's layers of that
// kind. tools/board/layer_bench.py compiles and runs this.
//
//   layer_bench <data.bin>
#include <chrono>
#include <cstdio>
#include <vector>

#include "../../firmware/common/chordformer.h"
#include "../../firmware/common/data_file.h"
#include "../../firmware/common/layer_bench.h"

// The multiplies one frame takes in every layer of the kind that the bench's
// layer i stands for: block 0's first feed-forward module stands for all of them.
size_t MultipliesOf(const Model &model, size_t i)
{
    size_t n   = 0;
    auto   add = [&n](const Linear &l) { n += l.rank ? l.rank * (l.rows + l.cols) : l.rows * l.cols; };
    for(const Block &b : model.blocks)
    {
        if(i == 0) add(b.ffn1.in), add(b.ffn2.in);
        if(i == 1) add(b.ffn1.out), add(b.ffn2.out), add(b.ffn1.down), add(b.ffn1.up), add(b.ffn2.down), add(b.ffn2.up);
        if(i == 2) add(b.conv_in);
        if(i == 3) add(b.conv_out);
        if(i == 4) add(b.attn_in);
        if(i == 5) add(b.attn_out);
    }
    if(i == 6) add(model.output);
    return n;
}

int main(int argc, char **argv)
{
    if(argc != 2)
    {
        fprintf(stderr, "usage: layer_bench <data.bin>\n");
        return 1;
    }

    // Step 1: load the model
    FILE *file = fopen(argv[1], "rb");
    if(!file) return 1;
    fseek(file, 0, SEEK_END);
    size_t bytes = ftell(file);
    fseek(file, 0, SEEK_SET);
    std::vector<uint32_t> data_file((bytes + 3) / 4);
    if(fread(data_file.data(), 1, bytes, file) != bytes) return 1;
    fclose(file);
    DataFile           data;
    Model              model;
    std::vector<float> widened(2 * data_file.size()); // room for a "TCH" model's floats: at most two 16-bit floats a word of the file
    if(!OpenData((const uint8_t *)data_file.data(), &data) || !LoadModel(data.model, &model, widened.data(), widened.size())) return 1;

    // Step 2: time each layer's cut on the same input as the board
    std::vector<float> in(kGroup * kMaxCols), out(kGroup * kHidden);
    FillBenchInput(in.data(), in.size());
    for(size_t i = 0; i < kBenchLayers; i++)
    {
        Linear cut = CutOf(BenchLayerOf(model, i));
        ApplyLinear(cut, in.data(), out.data());
        auto start = std::chrono::steady_clock::now();
        for(size_t pass = 0; pass < kBenchPasses; pass++) ApplyLinear(cut, in.data(), out.data());
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / kBenchPasses;
        printf("bench %s rows %zu cols %zu packed %d us %.3f prints %08x\n", kBenchNames[i], cut.rows, cut.cols, (int)cut.packed, us,
               (unsigned)Fingerprint(out.data(), kGroup * cut.rows * sizeof(float)));
    }

    // Step 3: the whole network's multiplies per frame, by kind of layer
    for(size_t i = 0; i < kBenchLayers; i++) printf("whole %s multiplies %zu\n", kBenchNames[i], MultipliesOf(model, i));
    return 0;
}
