#pragma once
#include <cstddef>
#include <cstdint>

#include "chordformer.h"

// What the layer timing runs, shared by the board (firmware/chordformer,
// "tinychord:bench") and the laptop (tools/board/layer_bench.cpp), so that both multiply
// the same weights by the same input and their outputs' fingerprints can be compared.

const size_t kBenchBytes  = 64 * 1024; // a layer is cut to the rows whose weights fit in this
const size_t kBenchPasses = 100;       // passes of kGroup frames that are timed

// The same input on both machines: whole numbers from a simple generator, turned
// into floats between -1 and 1 exactly. The board's sinf and the laptop's differ
// in the last bit, so they are not used.
inline void FillBenchInput(float *x, size_t n)
{
    uint32_t state = 12345;
    for(size_t i = 0; i < n; i++)
    {
        state = state * 1664525u + 1013904223u;
        x[i]  = (float)((int32_t)(state >> 8) - (1 << 23)) / (float)(1 << 23);
    }
}

// A layer cut to its first rows whose weights fit in kBenchBytes. A layer with no
// columns (attention with no heads left) has nothing to cut.
inline Linear CutOf(const Linear &layer)
{
    size_t row_bytes = RowBytes(layer, layer.cols);
    Linear cut       = layer;
    if(row_bytes == 0 || layer.rank) return cut; // a low-rank pair is left whole (the main program skips it)
    cut.rows = kBenchBytes / row_bytes < layer.rows ? kBenchBytes / row_bytes : layer.rows;
    return cut;
}

// The layers timed: the first block's layer of each kind, and the output layer. For
// attention, the first block that still has heads.
const size_t kBenchLayers = 7;
const char  *const kBenchNames[kBenchLayers] = {"ffn1_in", "ffn1_out", "conv_in", "conv_out", "attn_in", "attn_out", "output"};
inline const Linear &BenchLayerOf(const Model &model, size_t i)
{
    size_t k = 0;
    while(k + 1 < kBlocks && model.blocks[k].attn_out.cols == 0) k++;
    const Block &b = model.blocks[0], &a = model.blocks[k];
    const Linear *readout = b.ffn1.up.rows ? &b.ffn1.down : &b.ffn1.out; // a low-rank readout's wide half
    const Linear *layers[kBenchLayers] = {&b.ffn1.in, readout, &b.conv_in, &b.conv_out, &a.attn_in, &a.attn_out, &model.output};
    return *layers[i];
}
