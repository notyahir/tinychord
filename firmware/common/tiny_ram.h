#pragma once
#include <csetjmp>

#include "chordformer.h"
#include "decoder.h"

// The network and the decoder for the 256 KB program (firmware/chordformer_256k): the same numbers as
// RunModel, RunOutput and DecodeChords, in less memory. Ideas from MCUNet's TinyEngine and from MCUNetV2:
//
// - Memory planned for the model loaded, not for the largest one (TinyEngine): every stage's scratch
//   comes from one arena, sized by the model's own units, channels and heads, and is given back when the
//   stage ends, so the arena only needs to hold the largest stage. firmware/chordformer keeps four
//   whole-clip arrays of 256 numbers a frame and sizes its scratch on the stack for a model with nothing
//   removed.
// - Patch-based inference in time (MCUNetV2): attention's queries are made, used and dropped a piece of
//   the clip at a time. Only the clip's keys and values stay whole (a key stands for `pool` frames read). The
//   convolution module cannot go by pieces: its group norm takes one mean over the whole clip, so its
//   arrays stay whole, but sized for the module's own channels.
// - Each frame's scores go to the decoder as soon as they are made, so no array holds them all. The
//   decoder's back pointers take 9 bits each instead of 16.
//
// Pieces start on the 4-frame groups the matrix multiply uses, and every number is computed with the
// same operations in the same order as in chordformer.h and decoder.h, so the scores, the fingerprints
// and the chords are the same bytes (tools/laptop/tiny_check.cpp checks this against RunModel and DecodeChords).

// One block of floats handed out in order and taken back in order: each stage takes its scratch and
// gives it back when it ends.
struct Arena
{
    float *base;
    size_t size;     // floats
    size_t used;     // floats handed out now
    size_t peak;     // the most handed out at once
    bool   overflow; // a stage asked for more than there is, and the run ended there
    jmp_buf full;    // where Take goes then: back to the start of RunModelIntoDecoder, which returns
};

// An arena over `size` floats at `base`, with nothing handed out.
inline Arena MakeArena(float *base, size_t size) { return Arena{base, size, 0, 0, false}; }

// n floats, rounded up to a multiple of 4. If they do not fit, the arena says so and the run ends:
// nothing is handed out, so nothing outside the arena is written, however large the request. Only code
// that RunModelIntoDecoder calls may call this: the jump goes back there.
inline float *Take(Arena &arena, size_t n)
{
    n = (n + 3) & ~size_t(3);
    if(arena.used + n > arena.size)
    {
        arena.overflow = true;
        longjmp(arena.full, 1);
    }
    float *p = arena.base + arena.used;
    arena.used += n;
    if(arena.used > arena.peak) arena.peak = arena.used;
    return p;
}

const size_t kPiece = 16; // frames of a clip attention handles at a time: a multiple of kGroup
static_assert(kPiece % kGroup == 0, "pieces start on the multiply's groups");

// ForEachFrame for frames first to end - 1, its scratch taken from the arena and sized for this
// layer. first is a multiple of kGroup, so the groups are the ones ForEachFrame makes.
template <class Before, class After>
inline void ForEachFrameIn(Arena &arena, const Linear &layer, size_t first, size_t end, Before before, After after)
{
    const size_t mark = arena.used;
    float       *in = Take(arena, kGroup * layer.cols), *out = Take(arena, kGroup * layer.rows);
    for(size_t t = first; t < end; t += kGroup)
    {
        size_t n = end - t < kGroup ? end - t : kGroup;
        memset(in, 0, kGroup * layer.cols * sizeof(float));
        for(size_t f = 0; f < n; f++) before(t + f, in + f * layer.cols);
        ApplyLinear(layer, in, out);
        for(size_t f = 0; f < n; f++) after(t + f, out + f * layer.rows);
    }
    arena.used = mark;
}

// AddFeedForward, with its scratch sized for this module's hidden units.
inline void AddFeedForwardIn(Arena &arena, const FeedForward &ffn, const Workspace &ws)
{
    const size_t units = ffn.in.rows, mark = arena.used;
    float       *normed = Take(arena, kGroup * kWidth), *hidden = Take(arena, kGroup * units), *out = Take(arena, kGroup * kWidth);
    for(size_t t = 0; t < ws.frames; t += kGroup)
    {
        size_t n = ws.frames - t < kGroup ? ws.frames - t : kGroup;
        memset(normed, 0, kGroup * kWidth * sizeof(float));
        for(size_t f = 0; f < n; f++) LayerNorm(ffn.norm, ws.x + (t + f) * kWidth, normed + f * kWidth);
        ApplyLinear(ffn.in, normed, hidden);
        for(size_t i = 0; i < n * units; i++) hidden[i] = Silu(hidden[i]);
        if(ffn.up.rows == 0)
            ApplyLinear(ffn.out, hidden, out);
        else
        {
            ApplyLinear(ffn.down, hidden, normed); // normed is free again: the low-rank numbers go there
            ApplyLinear(ffn.up, normed, out);
        }
        for(size_t f = 0; f < n; f++)
        {
            float *x = ws.x + (t + f) * kWidth;
            for(size_t c = 0; c < kWidth; c++) x[c] += 0.5f * out[f * kWidth + c];
        }
    }
    arena.used = mark;
}

// AddConvolution, with its two arrays sized for this module's channels instead of 256. Both stay
// whole. For the depthwise outputs there is no choice: the group norm takes one mean over the whole clip.
inline void AddConvolutionIn(Arena &arena, const Block &block, const Workspace &ws)
{
    const size_t frames = ws.frames, channels = block.conv_out.cols, kernel = block.kernel, reach = kernel / 2, mark = arena.used;
    float       *b = Take(arena, channels * frames);

    // Steps 1 and 2: per frame, normalise, widen and gate (GLU), one channel's frames side by side.
    // Then each channel is filtered along time by its own taps
    {
        const size_t inner = arena.used;
        float       *a     = Take(arena, channels * frames);
        ForEachFrameIn(arena, block.conv_in, 0, frames,
                       [&](size_t t, float *in) { LayerNorm(block.conv_norm, ws.x + t * kWidth, in); },
                       [&](size_t t, const float *wide) {
                           for(size_t c = 0; c < channels; c++) a[c * frames + t] = wide[c] * Sigmoid(wide[c + channels]);
                       });
        for(size_t c = 0; c < channels; c++)
        {
            const float *taps = block.depthwise + c * kernel;
            const float *in   = a + c * frames;
            float       *out  = b + c * frames;
            for(size_t t = 0; t < frames; t++)
            {
                // Output t reads inputs t - reach to t + reach; beyond the clip's ends they count as zero
                size_t first = t < reach ? reach - t : 0;
                size_t end   = t + reach < frames ? kernel : frames + reach - t;
                out[t]       = block.depthwise_bias[c] + Dot(taps + first, in + t + first - reach, end - first);
            }
        }
        arena.used = inner;
    }

    // Step 3: group normalisation uses one mean and one variance over every channel and frame of the clip
    size_t count = frames * channels;
    double sum = 0.0, squares = 0.0;
    for(size_t i = 0; i < count; i++)
    {
        sum += b[i];
        squares += (double)b[i] * b[i];
    }
    float mean  = (float)(sum / count);
    float scale = 1.0f / sqrtf((float)(squares / count - (sum / count) * (sum / count)) + 1e-5f);

    // Step 4: per frame, normalise, SiLU, mix the channels back into 256 numbers, and add to the stream
    ForEachFrameIn(arena, block.conv_out, 0, frames,
                   [&](size_t t, float *in) {
                       for(size_t c = 0; c < channels; c++) in[c] = Silu((b[c * frames + t] - mean) * scale * block.group_norm.weight[c] + block.group_norm.bias[c]);
                   },
                   [&](size_t t, const float *out) {
                       float *x = ws.x + t * kWidth;
                       for(size_t c = 0; c < kWidth; c++) x[c] += out[c];
                   });
    arena.used = mark;
}

// AddAttention16, a piece of the clip at a time: the keys and values for the whole clip first, then
// for each piece of kPiece frames its queries, every head's results, and the readout into the stream.
// Each head's keys and values are turned into whole numbers again for every piece, the same way each time.
inline void AddAttention16In(Arena &arena, const Block &block, const Workspace &ws)
{
    static_assert(kPairs == 8, "the match below is written out for 8 pairs");
    const size_t frames = ws.frames, keys = ws.keys, pool = ws.pool, last = keys - 1, half = (keys + 1) / 2;
    const size_t inner = block.attn_out.cols, heads = inner / kHeadWidth, mark = arena.used;
    float       *sums = Take(arena, keys * kWidth), *k = Take(arena, keys * inner), *v = sums; // a value takes the place of the sum it came from

    // Step 1: per frame, normalise and add the normalised frame to its key's sum. The queries come
    // later, per piece
    {
        const size_t inner_mark = arena.used;
        float       *normed     = Take(arena, kWidth);
        memset(sums, 0, keys * kWidth * sizeof(float));
        for(size_t t = 0; t < frames; t++)
        {
            LayerNorm(block.attn_norm, ws.x + t * kWidth, normed);
            float *sum = sums + (t / pool) * kWidth;
            for(size_t c = 0; c < kWidth; c++) sum[c] += normed[c];
        }
        arena.used = inner_mark;
    }

    // Step 2: per key, the average of its frames gives the key and the value
    ForEachFrameIn(arena, Rows(block.attn_in, inner, 2 * inner), 0, keys,
                   [&](size_t g, float *in) {
                       float share = 1.0f / (float)(frames - g * pool < pool ? frames - g * pool : pool);
                       for(size_t c = 0; c < kWidth; c++) in[c] = sums[g * kWidth + c] * share;
                   },
                   [&](size_t g, const float *key_value) {
                       memcpy(k + g * inner, key_value, inner * sizeof(float));
                       memcpy(v + g * inner, key_value + inner, inner * sizeof(float));
                   });

    // Steps 3 and 4, a piece at a time
    uint32_t       *key_pairs    = (uint32_t *)Take(arena, keys * kPairs);       // each key's 16 numbers
    uint32_t       *value_pairs  = (uint32_t *)Take(arena, kHeadWidth * half);   // for each of the head's 16 numbers, every key's value, two keys to a word
    uint32_t       *weight_pairs = (uint32_t *)Take(arena, half);                // every key's weight, two keys to a word
    int32_t        *matches      = (int32_t *)Take(arena, keys);
    float          *q            = Take(arena, kPiece * inner);
    const uint16_t *powers       = PowerTable();
    const float     query_scale  = 1.0f / sqrtf((float)kHeadWidth);
    const uint32_t  last_share   = (uint32_t)RoundToInt(32768.0f * (float)(frames - last * pool) / (float)pool);
    for(size_t start = 0; start < frames; start += kPiece)
    {
        const size_t end = frames - start < kPiece ? frames : start + kPiece;

        // Step 3a: the piece's queries
        ForEachFrameIn(arena, Rows(block.attn_in, 0, inner), start, end,
                       [&](size_t t, float *in) { LayerNorm(block.attn_norm, ws.x + t * kWidth, in); },
                       [&](size_t t, const float *query) { memcpy(q + (t - start) * inner, query, inner * sizeof(float)); });

        for(size_t h = 0; h < heads; h++)
        {
            // Step 3b: this head's keys and values as whole numbers
            const float *head_k = k + h * kHeadWidth, *head_v = v + h * kHeadWidth;
            float        key_peak = 1e-20f, value_peak = 1e-20f;
            for(size_t g = 0; g < keys; g++)
                for(size_t d = 0; d < kHeadWidth; d++)
                {
                    key_peak   = fmaxf(key_peak, fabsf(head_k[g * inner + d]));
                    value_peak = fmaxf(value_peak, fabsf(head_v[g * inner + d]));
                }
            const float key_to_whole = 8191.0f / key_peak, value_to_whole = 32767.0f / value_peak;
            for(size_t g = 0; g < keys; g++)
                for(size_t j = 0; j < kPairs; j++)
                    key_pairs[g * kPairs + j] = PackPair(head_k[g * inner + 2 * j] * key_to_whole, head_k[g * inner + 2 * j + 1] * key_to_whole);
            for(size_t d = 0; d < kHeadWidth; d++)
                for(size_t p = 0; p < half; p++)
                    value_pairs[d * half + p] = PackPair(head_v[2 * p * inner + d] * value_to_whole, 2 * p + 1 < keys ? head_v[(2 * p + 1) * inner + d] * value_to_whole : 0.0f);

            for(size_t t = start; t < end; t++)
            {
                // Step 3c: the frame's query as 14-bit whole numbers
                float *query      = q + (t - start) * inner + h * kHeadWidth;
                float  query_peak = 1e-20f;
                for(size_t d = 0; d < kHeadWidth; d++) query_peak = fmaxf(query_peak, fabsf(query[d]));
                const float to_whole = 8191.0f / query_peak;
                uint32_t    query_pairs[kPairs];
                for(size_t j = 0; j < kPairs; j++) query_pairs[j] = PackPair(query[2 * j] * to_whole, query[2 * j + 1] * to_whole);

                // Step 3d: its match with every key
                int32_t best = INT32_MIN;
                for(size_t g = 0; g < keys; g++)
                {
                    const uint32_t *key = key_pairs + g * kPairs;
                    uint32_t        sum = MulAddPairs(query_pairs[0], key[0], 0);
                    sum                 = MulAddPairs(query_pairs[1], key[1], sum);
                    sum                 = MulAddPairs(query_pairs[2], key[2], sum);
                    sum                 = MulAddPairs(query_pairs[3], key[3], sum);
                    sum                 = MulAddPairs(query_pairs[4], key[4], sum);
                    sum                 = MulAddPairs(query_pairs[5], key[5], sum);
                    sum                 = MulAddPairs(query_pairs[6], key[6], sum);
                    sum                 = MulAddPairs(query_pairs[7], key[7], sum);
                    matches[g]          = (int32_t)sum;
                    if((int32_t)sum > best) best = (int32_t)sum;
                }

                // Step 3e: every key's weight (see AddAttention16)
                float    steps_per_unit = (query_peak / 8191.0f) * (key_peak / 8191.0f) * query_scale * ((float)kPowerSteps / 0.693147181f);
                uint32_t bits;
                memcpy(&bits, &steps_per_unit, sizeof(bits));
                const uint32_t mantissa = ((bits & 0x007fffff) | 0x00800000) << 8;
                const int32_t  shift    = 158 - (int32_t)(bits >> 23);
                const bool     fine     = shift >= 32;
                const uint32_t down     = fine ? (shift - 32 > 31 ? 31 : shift - 32) : 0;
                uint32_t       total = 0, pair = 0;
                for(size_t g = 0; g < keys; g++)
                {
                    uint32_t gap      = (uint32_t)(best - matches[g]);
                    uint32_t steps    = fine ? (uint32_t)(((uint64_t)gap * mantissa) >> 32) >> down : Steps(gap, mantissa, shift < 0 ? 0 : shift);
                    uint32_t halvings = steps / kPowerSteps;
                    uint32_t weight   = halvings < 16 ? (uint32_t)powers[steps % kPowerSteps] >> halvings : 0;
                    if(g == last) weight = (weight * last_share) >> 15;
                    total += weight;
                    if(g % 2 == 0)
                        pair = weight;
                    else
                        weight_pairs[g / 2] = pair | (weight << 16);
                }
                if(keys % 2 == 1) weight_pairs[last / 2] = pair;

                // Step 3f: the head's result is that weighted mix of every key's value
                const float back = (value_peak / 32767.0f) / (float)total;
                for(size_t d = 0; d < kHeadWidth; d++)
                {
                    const uint32_t *values = value_pairs + d * half;
                    uint64_t        sum    = 0;
                    for(size_t p = 0; p < half; p++) sum = MulAddPairsLong(weight_pairs[p], values[p], sum);
                    query[d] = LongToFloat((int64_t)sum) * back;
                }
            }
        }

        // Step 4: the piece's frames mix the heads back into 256 numbers and add them to the stream
        ForEachFrameIn(arena, block.attn_out, start, end,
                       [&](size_t t, float *in) { memcpy(in, q + (t - start) * inner, inner * sizeof(float)); },
                       [&](size_t t, const float *out) {
                           float *x = ws.x + t * kWidth;
                           for(size_t c = 0; c < kWidth; c++) x[c] += out[c];
                       });
    }
    arena.used = mark;
}

// RunBlock, with every stage's scratch in the arena. Attention runs on 16-bit whole numbers.
inline void RunBlockIn(Arena &arena, const Block &block, const Workspace &ws, uint32_t (*now)() = nullptr, StageTicks *ticks = nullptr)
{
    StageTicks unused;
    if(!ticks) ticks = &unused;
    uint32_t last = now ? now() : 0;
    AddFeedForwardIn(arena, block.ffn1, ws);
    Lap(now, &last, &ticks->feed_forward);
    AddConvolutionIn(arena, block, ws);
    Lap(now, &last, &ticks->convolution);
    if(block.attn_out.cols == 0)
        AddBiasOnly(block.attn_out, ws);
    else
        AddAttention16In(arena, block, ws);
    Lap(now, &last, &ticks->attention);
    AddFeedForwardIn(arena, block.ffn2, ws);
    for(size_t t = 0; t < ws.frames; t++) LayerNorm(block.final_norm, ws.x + t * kWidth, ws.x + t * kWidth);
    Lap(now, &last, &ticks->feed_forward);
}

// DecodeChords a frame at a time. The back pointers take 9 bits each: the table has at most 512 chords.
static_assert(kMaxChords <= 512, "a back pointer fits 9 bits");
struct StreamDecoder
{
    const ChordTable *table;
    float             change_penalty;
    float             best[kMaxChords];
    size_t            leader;
    size_t            frames; // frames decoded so far
    uint8_t          *back;   // 9 bits for each chord of every frame after the first
};

// Bytes of back pointers for a clip of this many frames, with 4 to spare for whole-word reads.
inline size_t BackBytes(size_t frames, size_t chords) { return (frames * chords * 9 + 7) / 8 + 4; }

// Writes back pointer number i, 9 bits.
inline void PutBack(uint8_t *bits, size_t i, uint16_t value)
{
    size_t   at = i * 9, byte = at / 8, shift = at % 8;
    uint32_t word;
    memcpy(&word, bits + byte, 4);
    word = (word & ~(0x1ffu << shift)) | ((uint32_t)value << shift);
    memcpy(bits + byte, &word, 4);
}

// Reads back pointer number i.
inline uint16_t GetBack(const uint8_t *bits, size_t i)
{
    size_t   at = i * 9, byte = at / 8, shift = at % 8;
    uint32_t word;
    memcpy(&word, bits + byte, 4);
    return (uint16_t)((word >> shift) & 0x1ff);
}

// Starts a clip with no frames decoded. back is where its back pointers go (BackBytes).
inline void StartDecoder(StreamDecoder &d, const ChordTable &table, uint8_t *back, float change_penalty)
{
    d.table          = &table;
    d.change_penalty = change_penalty;
    d.back           = back;
    d.leader         = 0;
    d.frames         = 0;
}

// Takes the next frame's log-probabilities: the steps of DecodeChords for that frame.
inline void DecodeFrame(StreamDecoder &d, const float *frame)
{
    const ChordTable &table = *d.table;
    if(d.frames == 0)
    {
        for(size_t j = 0; j < table.count; j++) d.best[j] = -INFINITY;
        d.best[0] = Fit(table.chords[0], frame, table.head_sizes);
    }
    else
    {
        const size_t t           = d.frames;
        float        change      = d.best[d.leader] - d.change_penalty;
        float        top         = -INFINITY;
        size_t       next_leader = 0;
        for(size_t j = 0; j < table.count; j++)
        {
            bool stay = d.best[j] > change;
            PutBack(d.back, t * table.count + j, (uint16_t)(stay ? j : d.leader));
            d.best[j] = (stay ? d.best[j] : change) + Fit(table.chords[j], frame, table.head_sizes);
            if(d.best[j] > top)
            {
                top         = d.best[j];
                next_leader = j;
            }
        }
        d.leader = next_leader;
    }
    d.frames++;
}

// Walks back from the best final chord to read off the path, as DecodeChords does.
inline void FinishDecoder(const StreamDecoder &d, uint16_t *picks)
{
    const size_t frames = d.frames, count = d.table->count;
    picks[frames - 1]   = (uint16_t)d.leader;
    for(size_t t = frames - 1; t > 0; t--) picks[t - 1] = GetBack(d.back, t * count + picks[t]);
}

// What firmware/chordformer prints about the scores: the fingerprint of the network's scores and of
// the log-probabilities the decoder read, both over every frame in order.
struct ScorePrints
{
    uint32_t scores        = 2166136261u;
    uint32_t probabilities = 2166136261u;
};

// RunOutput and the decoder together: each frame's scores, as soon as they are made, are fingerprinted,
// turned into log-probabilities (ToLogProbabilities, which works a frame at a time), fingerprinted
// again and decoded.
inline void RunOutputIntoDecoder(Arena &arena, const Model &model, const Workspace &ws, StreamDecoder &decoder, ScorePrints &prints)
{
    ForEachFrameIn(arena, model.output, 0, ws.frames,
                   [&](size_t t, float *in) { memcpy(in, ws.x + t * kWidth, kWidth * sizeof(float)); },
                   [&](size_t t, const float *out) {
                       float frame[kScores];
                       memcpy(frame, out, kScores * sizeof(float));
                       prints.scores = Fingerprint(frame, sizeof(frame), prints.scores);
                       ToLogProbabilities(frame, 1, decoder.table->head_sizes);
                       prints.probabilities = Fingerprint(frame, sizeof(frame), prints.probabilities);
                       DecodeFrame(decoder, frame);
                   });
}

// The network on a clip whose stream is already in `stream` (frames rows of kWidth: the 252 bins the
// model reads, in decibels, then 4 zeros, as LoadFeatures leaves them), its scores straight into the
// decoder. Attention runs on 16-bit whole numbers. With prints, the fingerprint of the stream after
// each block is stored there. If a stage needs more scratch than the arena has, the run ends at that
// stage and arena.overflow is set: the decoder has then not seen every frame and must not be finished.
inline void RunModelIntoDecoder(Arena &arena, const Model &model, float *stream, size_t frames, size_t pool, StreamDecoder &decoder,
                                ScorePrints &score_prints, uint32_t (*now)() = nullptr, StageTicks *ticks = nullptr, uint32_t *prints = nullptr)
{
    if(setjmp(arena.full)) return; // Take came back here: a request did not fit
    StageTicks unused;
    if(!ticks) ticks = &unused;
    Workspace ws;
    ws.x      = stream;
    ws.a      = ws.b = ws.c = nullptr;
    ws.head_k = ws.head_v = ws.weights = nullptr;
    ws.frames = frames;
    ws.pool   = pool;
    ws.keys   = Keys(frames, pool);
    ws.whole  = true;
    for(size_t i = 0; i < kBlocks; i++)
    {
        RunBlockIn(arena, model.blocks[i], ws, now, ticks);
        if(prints) prints[i] = Fingerprint(ws.x, frames * kWidth * sizeof(float));
    }
    uint32_t last = now ? now() : 0;
    RunOutputIntoDecoder(arena, model, ws, decoder, score_prints);
    Lap(now, &last, &ticks->output);
}
