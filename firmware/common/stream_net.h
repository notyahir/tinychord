#pragma once
// The streaming network: one frame in, its 100 scores out, keeping what later frames need. It runs a streaming
// model (models/stream_0.17_8bit) and is built from chordformer.h's own pieces (LayerNorm, ApplyLinear, Sigmoid,
// Silu, Dot, ExpOfNegative), so the arithmetic is that of every other model. What differs from RunModel:
//   - attention: the new frame's query meets the keys and values of itself and the `keys` - 1 frames before it,
//     kept in a ring, and nothing after;
//   - the depthwise filter reads the frame and the taps - 1 frames before it (tap k reads frame t - taps + 1 + k);
//     before the stream has that many frames the missing ones count as zero, as PyTorch's left padding;
//   - the group norm is a fixed scale and shift per channel (worked out when the model file was written), with no
//     mean or variance.
// A matrix still takes kGroup frames a pass: the frame goes in slot 0 and the other three are zeros. Each frame's
// whole-number rounding depends on that frame alone, so the result is the same as in a group of real frames.
#include <cstring>

#include "chordformer.h"

#ifndef STREAM_KEYS_MOST
#define STREAM_KEYS_MOST 128
#endif
const size_t kStreamKeysMost = STREAM_KEYS_MOST; // the most past frames a stream can keep (5 s at every 4th frame is 54)

struct Stream
{
    const Model *model;
    size_t       keys;  // past frames attention keeps, the frame itself included
    size_t       count; // frames taken so far
    float       *k[kBlocks], *v[kBlocks]; // each block's ring of keys and values: keys x inner
    float       *history[kBlocks];        // each block's last filter inputs, oldest first: taps x channels
};

// The floats a stream keeps between frames, for a model and a number of keys.
inline size_t StreamFloats(const Model &model, size_t keys)
{
    size_t n = 0;
    for(size_t i = 0; i < kBlocks; i++) n += 2 * keys * model.blocks[i].attn_out.cols + model.blocks[i].kernel * model.blocks[i].conv_out.cols;
    return n;
}

// Starts a stream over `memory` (StreamFloats floats), as if nothing had been heard.
inline void StartStream(Stream *s, const Model &model, size_t keys, float *memory)
{
    s->model = &model;
    s->keys  = keys;
    s->count = 0;
    memset(memory, 0, StreamFloats(model, keys) * sizeof(float));
    for(size_t i = 0; i < kBlocks; i++)
    {
        const Block &b = model.blocks[i];
        s->k[i]        = memory;
        s->v[i]        = s->k[i] + keys * b.attn_out.cols;
        s->history[i]  = s->v[i] + keys * b.attn_out.cols;
        memory         = s->history[i] + b.kernel * b.conv_out.cols;
    }
}

// x += 0.5 * feed_forward(x) for one frame.
inline void StepFeedForward(const FeedForward &ffn, float *x)
{
    static float normed[kGroup * kWidth], hidden[kGroup * kHidden], out[kGroup * kWidth];
    memset(normed, 0, sizeof(normed));
    LayerNorm(ffn.norm, x, normed);
    ApplyLinear(ffn.in, normed, hidden);
    for(size_t i = 0; i < ffn.in.rows; i++) hidden[i] = Silu(hidden[i]);
    if(ffn.up.rows == 0)
        ApplyLinear(ffn.out, hidden, out);
    else
    {
        ApplyLinear(ffn.down, hidden, normed);
        ApplyLinear(ffn.up, normed, out);
    }
    for(size_t c = 0; c < kWidth; c++) x[c] += 0.5f * out[c];
}

// x += conv(x) for one frame, the filter reading this block's kept inputs.
inline void StepConvolution(const Block &b, float *history, float *x)
{
    static float in[kGroup * kWidth], wide[kGroup * 3 * kWidth], out[kGroup * kWidth];
    const size_t channels = b.conv_out.cols, taps = b.kernel;
    memset(in, 0, sizeof(in));
    LayerNorm(b.conv_norm, x, in);
    ApplyLinear(b.conv_in, in, wide);
    memmove(history, history + channels, (taps - 1) * channels * sizeof(float));
    float *newest = history + (taps - 1) * channels;
    for(size_t c = 0; c < channels; c++) newest[c] = wide[c] * Sigmoid(wide[c + channels]);
    memset(in, 0, sizeof(in));
    for(size_t c = 0; c < channels; c++)
    {
        float column[kKernel];
        for(size_t k = 0; k < taps; k++) column[k] = history[k * channels + c];
        float y = b.depthwise_bias[c] + Dot(b.depthwise + c * taps, column, taps);
        in[c]   = Silu(y * b.group_norm.weight[c] + b.group_norm.bias[c]);
    }
    ApplyLinear(b.conv_out, in, out);
    for(size_t c = 0; c < kWidth; c++) x[c] += out[c];
}

// x += attention(x) for one frame, over the kept keys and values of the last `keys` frames.
inline void StepAttention(const Block &b, Stream *s, size_t block, float *x)
{
    static float in[kGroup * kWidth], qkv[kGroup * 3 * kWidth], out[kGroup * kWidth], weights[kStreamKeysMost];
    const size_t inner = b.attn_out.cols, heads = inner / kHeadWidth;
    if(inner == 0)
    {
        for(size_t c = 0; c < kWidth; c++) x[c] += b.attn_out.bias[c];
        return;
    }
    memset(in, 0, sizeof(in));
    LayerNorm(b.attn_norm, x, in);
    ApplyLinear(b.attn_in, in, qkv);
    const size_t slot = s->count % s->keys;
    memcpy(s->k[block] + slot * inner, qkv + inner, inner * sizeof(float));
    memcpy(s->v[block] + slot * inner, qkv + 2 * inner, inner * sizeof(float));
    const size_t n = s->count + 1 < s->keys ? s->count + 1 : s->keys, first = s->count + 1 - n; // the frames kept, oldest first
    memset(in, 0, sizeof(in));
    for(size_t h = 0; h < heads; h++)
    {
        float scaled[kHeadWidth];
        for(size_t d = 0; d < kHeadWidth; d++) scaled[d] = qkv[h * kHeadWidth + d] * (1.0f / 4.0f); // 1 / sqrt(16)
        float best = -INFINITY;
        for(size_t g = 0; g < n; g++)
        {
            weights[g] = Dot(scaled, s->k[block] + ((first + g) % s->keys) * inner + h * kHeadWidth, kHeadWidth);
            best       = fmaxf(best, weights[g]);
        }
        float total = 0.0f;
        for(size_t g = 0; g < n; g++)
        {
            weights[g] = ExpOfNegative(weights[g] - best);
            total += weights[g];
        }
        for(size_t d = 0; d < kHeadWidth; d++)
        {
            float mixed = 0.0f;
            for(size_t g = 0; g < n; g++) mixed = fmaf(weights[g], s->v[block][((first + g) % s->keys) * inner + h * kHeadWidth + d], mixed);
            in[h * kHeadWidth + d] = mixed / total;
        }
    }
    ApplyLinear(b.attn_out, in, out);
    for(size_t c = 0; c < kWidth; c++) x[c] += out[c];
}

// Takes one frame of features (the kBins the model reads) and writes its kScores scores.
inline void StepStream(Stream *s, const float *features, float *scores)
{
    static float x[kWidth], in[kGroup * kWidth], out[kGroup * kWidth];
    memcpy(x, features, kBins * sizeof(float));
    for(size_t c = kBins; c < kWidth; c++) x[c] = 0.0f;
    for(size_t i = 0; i < kBlocks; i++)
    {
        const Block &b = s->model->blocks[i];
        StepFeedForward(b.ffn1, x);
        StepConvolution(b, s->history[i], x);
        StepAttention(b, s, i, x);
        StepFeedForward(b.ffn2, x);
        LayerNorm(b.final_norm, x, x);
    }
    memset(in, 0, sizeof(in));
    memcpy(in, x, sizeof(x));
    ApplyLinear(s->model->output, in, out);
    memcpy(scores, out, kScores * sizeof(float));
    s->count++;
}
