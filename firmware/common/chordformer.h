#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "int8_linear.h"

// ChordFormer's network: four Conformer blocks and an output layer.
// It reads the model part of data.bin in exactly the order tools/make_models/export_model.py writes it, and
// it compiles for the board and for the laptop.
//
// A model can be smaller than the released copy: tools/make_models/distill.py and prune.py remove
// hidden units from feed-forward modules, channels from convolution modules and
// heads from attention modules. Each module in the file says how many it has, and
// the sizes below are the most any module can have.
//
// The big matrices are 8-bit, 4-bit or 3-bit whole numbers and are multiplied as whole
// numbers. Everything else (normalisation, the gates, attention weights) is floating point.

const size_t kBins      = 252;  // CQT bins in one input frame
const size_t kWidth     = 256;  // numbers per frame flowing through the network
const size_t kHidden    = 1024; // hidden units inside a feed-forward module
const size_t kHeads     = 16;   // attention heads
const size_t kHeadWidth = kWidth / kHeads;
const size_t kKernel    = 31;   // the most taps a depthwise filter has (a file may give fewer)
const size_t kBlocks    = 4;
const size_t kScores    = 100;  // outputs per frame
const size_t kHeadCount = 6;    // the scores split into six groups, each picking one class

// A big matrix stored as whole numbers, with one scale per row and a float bias:
// 8-bit weights one a byte, 4-bit weights two a byte (packed), or 3-bit weights 32 to
// three words (three; see ApplyMatrix).
// With a rank above 0 it is a low-rank pair ("TCR" files, tools/make_models/distill.py
// --matrix-rank): x first goes through the down matrix (rank x cols) and then
// through w, which is rows x rank. rows and cols stay the pair's outer sizes.
struct Linear
{
    const float  *scale;
    const float  *bias;
    const int8_t *w;
    size_t        rows, cols;
    bool          packed;
    const float  *down_scale;
    const float  *down_bias;
    const int8_t *down_w;
    size_t        rank;
    bool          three; // 3-bit weights, 32 to three words ("TCR5" and "TCH5" files)
};

// How a matrix `width` columns wide holds its weights. A 3-bit file holds them 32 to three words when
// the columns are a multiple of 32. A matrix whose columns are not (the second half of a pair of rank
// 24) holds its 3-bit weights two a byte instead, as a 4-bit file does.
inline bool ThreeBits(const Linear &layer, size_t width) { return layer.three && width % 32 == 0; }
inline bool TwoAByte(const Linear &layer, size_t width) { return layer.packed || (layer.three && width % 32 != 0); }

// The bytes one row of a matrix `width` columns wide takes in the file.
inline size_t RowBytes(const Linear &layer, size_t width)
{
    return ThreeBits(layer, width) ? width / 32 * 12 : TwoAByte(layer, width) ? width / 2 : width;
}

// A normalisation layer: one weight and one bias per channel.
struct Norm
{
    const float *weight;
    const float *bias;
};

// A feed-forward module. Its readout is one matrix (out), or with a low rank two:
// down to `rank` numbers, then up to the stream's 256. Then out has no rows.
struct FeedForward
{
    Norm   norm;
    Linear in, out;
    Linear down, up;
};

struct Block
{
    FeedForward  ffn1;
    Norm         conv_norm;
    Linear       conv_in;
    const float *depthwise; // `kernel` taps for each channel, channel after channel
    const float *depthwise_bias;
    Norm         group_norm;
    Linear       conv_out;
    Norm         attn_norm;
    Linear       attn_in, attn_out;
    FeedForward  ffn2;
    Norm         final_norm;
    size_t       kernel; // taps of each depthwise filter: kKernel, or fewer (tools/make_models/distill.py --kernel)
};

struct Model
{
    Block  blocks[kBlocks];
    Linear output;
    size_t widened; // floats a "TCH" file stores in 16 bits, now held as 32-bit floats beside it
};

// A 16-bit float (IEEE half precision) as a 32-bit float. Exact: every 16-bit float
// has a 32-bit float of the same value. Written with whole-number steps, so both
// machines give the same bits.
inline float HalfToFloat(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exponent = (h >> 10) & 0x1fu, mantissa = h & 0x3ffu, bits;
    if(exponent == 31)
        bits = sign | 0x7f800000u | (mantissa << 13); // infinity, or not a number
    else if(exponent != 0)
        bits = sign | ((exponent + 112) << 23) | (mantissa << 13); // 112 = 127 - 15, the two formats' exponent offsets
    else if(mantissa == 0)
        bits = sign; // zero
    else
    {
        // below the smallest normal 16-bit float: shift the mantissa up until it has its leading 1
        exponent = 113;
        while(!(mantissa & 0x400u))
        {
            mantissa <<= 1;
            exponent--;
        }
        bits = sign | (exponent << 23) | ((mantissa & 0x3ffu) << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

// Walks through the model part of data.bin, handing out pointers into it. Nothing is copied, except
// that a "TCH" file's 16-bit floats are widened into `arena`.
struct Reader
{
    const uint8_t *at;
    bool           good;       // turns false when the file asks for something this code cannot run
    bool           packed;     // the file's big matrices hold two 4-bit weights a byte
    bool           three;      // or 3-bit weights, 32 to three words
    bool           low_rank;   // each feed-forward module says the rank of its readout (0: one full matrix)
    bool           ranked;     // every big matrix says its rank ("TCR" and "TCH" files)
    bool           half;       // every float is stored in 16 bits ("TCH" files)
    float         *arena;      // where 16-bit floats go once widened
    size_t         arena_left; // and how many more fit there

    // n floats, where they are in the file, or widened from 16 bits into the arena
    // and multiplied by `factor` (a power of 2, so exactly). The file pads each run of
    // 16-bit floats to a multiple of 4 bytes.
    const float *Floats(size_t n, float factor = 1.0f)
    {
        if(!half)
        {
            const float *f = (const float *)at;
            at += n * sizeof(float);
            return f;
        }
        const uint8_t *from = at;
        at += (2 * n + 3) / 4 * 4;
        if(n > arena_left)
        {
            good = false; // no room: the model is refused, and nothing is written
            return arena;
        }
        float *f = arena;
        for(size_t i = 0; i < n; i++)
        {
            uint16_t h;
            memcpy(&h, from + 2 * i, sizeof(h));
            f[i] = HalfToFloat(h) * factor;
        }
        arena += n;
        arena_left -= n;
        return f;
    }
    // A normalisation layer's weights and biases, one of each per channel.
    Norm ReadNorm(size_t channels = kWidth)
    {
        Norm n;
        n.weight = Floats(channels);
        n.bias   = Floats(channels);
        return n;
    }
    // A size a module carries in the file: how many hidden units, channels or heads it has.
    // It must be a whole number of `step`s, at most `most`, and at least one unless
    // `none_allowed`: an attention module may have no heads left.
    size_t ReadSize(size_t step, size_t most, bool none_allowed = false)
    {
        uint32_t size;
        memcpy(&size, at, sizeof(size));
        at += sizeof(size);
        if((size == 0 && !none_allowed) || size > most || size % step != 0)
        {
            good = false;
            size = most;
        }
        return size;
    }
    // One matrix: one scale and one bias per row, then the weights. A "TCH" file keeps
    // the scale of a matrix held two weights a byte as it is, and it is divided by 16
    // here, or by 32 for weights held 32 to three words (see ApplyMatrix).
    Linear ReadMatrix(size_t rows, size_t cols)
    {
        Linear l     = {};
        l.packed     = packed;
        l.three      = three;
        const bool two = TwoAByte(l, cols);
        l.scale      = Floats(rows, half && two ? 0.0625f : half && three ? 0.03125f : 1.0f);
        l.bias       = Floats(rows);
        l.w          = (const int8_t *)at;
        l.rows       = rows;
        l.cols       = cols;
        if(two && cols % 8 != 0) good = false; // two a byte, the multiply takes columns eight at a time
        size_t bytes = rows * RowBytes(l, cols);
        at += (bytes + 3) / 4 * 4; // the file pads each matrix to a multiple of 4 bytes
        return l;
    }
    // A big matrix. In a "TCR" file its rank comes first: 0 for one matrix, else a
    // multiple of 8 below 256, and then the low-rank pair's down and up matrices.
    Linear ReadLinear(size_t rows, size_t cols)
    {
        size_t rank = ranked ? ReadSize(8, kWidth - 8, true) : 0;
        if(rank == 0) return ReadMatrix(rows, cols);
        Linear down  = ReadMatrix(rank, cols);
        Linear l     = ReadMatrix(rows, rank);
        l.cols       = cols;
        l.rank       = rank;
        l.down_scale = down.scale;
        l.down_bias  = down.bias;
        l.down_w     = down.w;
        return l;
    }
    // A feed-forward module says how many hidden units it has after its norm. The
    // multiply takes columns four at a time, so the number must be a multiple of 4.
    // In a file with low-rank readouts the rank follows: 0 for one full matrix, else
    // a multiple of 8 below 256, and the readout is then two matrices.
    FeedForward ReadFeedForward()
    {
        FeedForward f;
        f.norm        = ReadNorm();
        size_t hidden = ReadSize(4, kHidden);
        size_t rank   = low_rank ? ReadSize(8, kWidth - 8, true) : 0;
        f.in          = ReadLinear(hidden, kWidth);
        f.out = f.down = f.up = Linear{};
        if(rank == 0)
            f.out = ReadLinear(kWidth, hidden);
        else
        {
            f.down = ReadLinear(rank, hidden);
            f.up   = ReadLinear(kWidth, rank);
        }
        return f;
    }
};

// Points a Model at the weights inside data.bin. Returns false if the file is
// not a model of the shape this code was written for. A file that starts "TCM4"
// holds its big matrices as 4-bit weights two to a byte, "TCM3" one weight a byte.
// "TCL4" and "TCL3" are the same with low-rank feed-forward readouts, "TCR4" and
// "TCR3" with a rank for every big matrix, and "TCH4" and "TCH3" as "TCR" with every
// float stored in 16 bits, which need `arena`: room for that many 32-bit floats,
// where they are widened. "TCR5" and "TCH5" hold 3-bit weights. The bytes must stay
// where they are for as long as the model is used, and must start on a 4-byte boundary.
inline bool LoadModel(const uint8_t *file, Model *model, float *arena = nullptr, size_t arena_floats = 0)
{
    const uint32_t expected[6] = {kBlocks, kWidth, kHidden, kHeads, kKernel, kScores};
    const bool     low_rank = memcmp(file, "TCL", 3) == 0, half = memcmp(file, "TCH", 3) == 0;
    const bool     ranked   = half || memcmp(file, "TCR", 3) == 0;
    if(!low_rank && !ranked && memcmp(file, "TCM", 3) != 0) return false;
    const bool packed = file[3] == '4', three = file[3] == '5';
    // The six sizes must be this code's, except that the depthwise filters may be shorter:
    // an odd number of taps up to kKernel
    uint32_t sizes[6];
    memcpy(sizes, file + 4, sizeof(sizes));
    const size_t kernel = sizes[4];
    sizes[4]            = kKernel;
    if((!packed && !three && file[3] != '3') || (three && !ranked) || memcmp(sizes, expected, sizeof(expected)) != 0 || kernel % 2 == 0 || kernel > kKernel) return false;

    Reader reader = {file + 4 + sizeof(expected), true, packed, three, low_rank, ranked, half, arena, half && arena ? arena_floats : 0};
    for(size_t i = 0; i < kBlocks; i++)
    {
        Block &b         = model->blocks[i];
        b.ffn1           = reader.ReadFeedForward();
        b.conv_norm      = reader.ReadNorm();
        size_t channels  = reader.ReadSize(4, kWidth); // the convolution module's channels
        b.conv_in        = reader.ReadLinear(2 * channels, kWidth);
        b.depthwise      = reader.Floats(kernel * channels);
        b.kernel         = kernel;
        b.depthwise_bias = reader.Floats(channels);
        b.group_norm     = reader.ReadNorm(channels);
        b.conv_out       = reader.ReadLinear(kWidth, channels);
        b.attn_norm      = reader.ReadNorm();
        size_t inner     = kHeadWidth * reader.ReadSize(1, kHeads, true); // 16 numbers for each attention head
        b.attn_in        = reader.ReadLinear(3 * inner, kWidth);
        b.attn_out       = reader.ReadLinear(kWidth, inner);
        b.ffn2           = reader.ReadFeedForward();
        b.final_norm     = reader.ReadNorm();
    }
    model->output  = reader.ReadLinear(kScores, kWidth);
    model->widened = half && arena ? arena_floats - reader.arena_left : 0;
    return reader.good;
}

// The board and the laptop must compute the same numbers, bit for bit, so that the
// laptop can stand in for the board. Two things would break that, and both are kept
// out of this code. A compiler may merge a multiply and an add into one step that
// rounds once, in places of its own choosing: the builds turn that off
// (-ffp-contract=off), and where the merged step is wanted for speed it is written
// out as fmaf(a, b, c) = a * b + c, which is one instruction on both machines. And
// the two math libraries round exp and log differently, so those are written here.

// exp(x) for x <= 0. Measured against the math library: within 2 parts in 10
// million for x above -5, and 2 parts in a million at x = -60, where the result
// is too small to matter. Attention needs it for every pair of frames, and the
// math library's expf costs the board about 150 cycles a call.
inline float ExpOfNegative(float x)
{
    // exp(x) = 2^n * exp(u), with n a whole number and u between -0.35 and 0.35
    int32_t n = (int32_t)(x * 1.44269504f - 0.5f); // x / ln 2, rounded to the nearest whole number
    if(n < -126) return 0.0f;                      // too small for a float to hold
    float u = x - (float)n * 0.693147181f;

    // exp(u) by its series, up to the u^6 term: 1 + u * (1 + u * (1/2 + u * (1/6 + ...)))
    float e = fmaf(u, 0.00138888889f, 0.00833333333f);
    e       = fmaf(u, e, 0.0416666667f);
    e       = fmaf(u, e, 0.166666667f);
    e       = fmaf(u, e, 0.5f);
    e       = fmaf(u, e, 1.0f);
    e       = fmaf(u, e, 1.0f);

    // 2^n, built directly from the bits of a float
    uint32_t bits = (uint32_t)(n + 127) << 23;
    float    power;
    memcpy(&power, &bits, sizeof(power));
    return e * power;
}

// ln(x) for x above 0, accurate to about 1 part in 10 million. Written out because
// the board's and the laptop's logf differ in the last bit.
inline float LogOf(float x)
{
    // x = m * 2^e, with e a whole number and m between 0.71 and 1.42
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    int32_t e = (int32_t)(bits >> 23) - 127;
    bits      = (bits & 0x007fffff) | 0x3f800000;
    float m;
    memcpy(&m, &bits, sizeof(m));
    if(m > 1.41421356f)
    {
        m *= 0.5f;
        e++;
    }

    // ln(m) = 2 * (z + z^3 / 3 + z^5 / 5 + ...) with z = (m - 1) / (m + 1), up to the z^9 term
    float z = (m - 1.0f) / (m + 1.0f), z2 = z * z;
    float series = z * (2.0f + z2 * (0.666666667f + z2 * (0.4f + z2 * (0.285714286f + z2 * 0.222222222f))));
    return (float)e * 0.693147181f + series;
}

// 1 / (1 + exp(-x)), written so that exp only ever sees a negative number.
inline float Sigmoid(float x)
{
    float e = ExpOfNegative(x < 0.0f ? x : -x);
    return x < 0.0f ? e / (1.0f + e) : 1.0f / (1.0f + e);
}
// SiLU: x times its sigmoid.
inline float Silu(float x) { return x * Sigmoid(x); }

// Returns the sum of a[i] * b[i]. Four running sums are kept, so that one
// addition does not have to wait for the one before it.
inline float Dot(const float *a, const float *b, size_t n)
{
    float  s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t i = 0, fours = n / 4 * 4;
    for(; i < fours; i += 4)
    {
        s0 = fmaf(a[i], b[i], s0);
        s1 = fmaf(a[i + 1], b[i + 1], s1);
        s2 = fmaf(a[i + 2], b[i + 2], s2);
        s3 = fmaf(a[i + 3], b[i + 3], s3);
    }
    for(; i < n; i++) s0 = fmaf(a[i], b[i], s0);
    return (s0 + s1) + (s2 + s3);
}

// Rounds to the nearest whole number, halves away from zero. Written out so the
// board and the laptop round the same way.
inline int32_t RoundToInt(float v) { return (int32_t)(v + (v >= 0.0f ? 0.5f : -0.5f)); }

const size_t kGroup = 4; // frames pushed through a matrix in one pass

// y = w * x + bias for kGroup frames at once. x holds kGroup input vectors one
// after another, and y receives kGroup output vectors the same way.
//
// The multiply runs on whole numbers: each frame's input is scaled so its largest
// value becomes 8191 (14 bits). With 8-bit weights and at most 1024 columns the
// 32-bit sums cannot overflow: 127 * 8191 * 1024 < 2^31.
//
// Taking kGroup frames per pass is what makes this fast on the board. The weights
// come out of slow memory once for all of them, and each word of four weights is
// unpacked once and used kGroup times.
//
// Packed 4-bit weights come eight to a word: in each byte, one column's weight in
// the high half and the weight of the column four further on in the low half.
// Masking a word to the high halves gives four columns laid out as 8-bit weights,
// each 16 times its value, and shifting it left by 4 first gives the other four.
// The export stores the row's scale divided by 16 to make up for it, so the result
// is the same, to the bit, as the same weights stored one a byte. 16 * 7 is at most
// 127, so the sums cannot overflow either.
//
// This is one matrix; ApplyLinear below also takes a low-rank pair.
inline void ApplyMatrix(const Linear &layer, const float *x, float *y)
{
    static_assert(kGroup == 4, "the loop below is written out for four frames");

    // Step 1: turn each frame into 14-bit whole numbers, packed as 16-bit pairs (x0, x2), (x1, x3).
    // The frames are interleaved: for each pair position, the four frames' words sit side by side.
    uint32_t pairs[kMaxCols / 2 * kGroup];
    float    from_whole[kGroup];
    for(size_t f = 0; f < kGroup; f++)
    {
        const float *frame = x + f * layer.cols;
        float        peak  = 1e-20f; // not zero, so an all-zero input does not divide by zero
        for(size_t c = 0; c < layer.cols; c++) peak = fmaxf(peak, fabsf(frame[c]));
        float to_whole = 8191.0f / peak;
        from_whole[f]  = peak / 8191.0f;
        for(size_t c = 0; c < layer.cols; c += 4)
        {
            uint32_t x0 = (uint16_t)RoundToInt(frame[c] * to_whole);
            uint32_t x1 = (uint16_t)RoundToInt(frame[c + 1] * to_whole);
            uint32_t x2 = (uint16_t)RoundToInt(frame[c + 2] * to_whole);
            uint32_t x3 = (uint16_t)RoundToInt(frame[c + 3] * to_whole);
            pairs[(c / 2) * kGroup + f]     = x0 | (x2 << 16);
            pairs[(c / 2 + 1) * kGroup + f] = x1 | (x3 << 16);
        }
    }

    // Step 2: one pass through the weights, a row at a time, keeping one running sum per frame
    for(size_t r = 0; r < layer.rows; r++)
    {
        const uint32_t *p  = pairs;
        uint32_t        s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        if(ThreeBits(layer, layer.cols))
        {
            // 3-bit weights, 32 columns in three words (tools/make_models/export_model.py, three_bits). In each byte,
            // bits 7 to 5 and 4 to 2 hold two groups of four columns; the two bits left in each byte of the
            // first two words, with one bit from each byte of the third, hold two more. Each group comes
            // out as four columns in the top 3 bits of four bytes, 32 times its value, which the scale
            // makes up for: the sums are 32 times those of the same weights one a byte, exactly, and
            // 32 * 3 is at most 127.
            // Each group is unpacked just before it is used: kept in an array of eight, the compiler
            // puts the groups on the stack and reads them back one at a time.
            const uint8_t *w = (const uint8_t *)layer.w + r * RowBytes(layer, layer.cols);
            auto group = [&](uint32_t four) {
                const uint32_t even = WidenBytes02(four), odd = WidenBytes13(four);
                s0 = MulAddPairs(even, p[0], s0);
                s1 = MulAddPairs(even, p[1], s1);
                s2 = MulAddPairs(even, p[2], s2);
                s3 = MulAddPairs(even, p[3], s3);
                s0 = MulAddPairs(odd, p[4], s0);
                s1 = MulAddPairs(odd, p[5], s1);
                s2 = MulAddPairs(odd, p[6], s2);
                s3 = MulAddPairs(odd, p[7], s3);
                p += 2 * kGroup;
            };
            for(size_t c = 0; c < layer.cols; c += 32, w += 12)
            {
                uint32_t w0, w1, w2;
                memcpy(&w0, w, 4);
                memcpy(&w1, w + 4, 4);
                memcpy(&w2, w + 8, 4);
                group(w0 & 0xE0E0E0E0u);
                group((w0 << 3) & 0xE0E0E0E0u);
                group(w1 & 0xE0E0E0E0u);
                group((w1 << 3) & 0xE0E0E0E0u);
                group(w2 & 0xE0E0E0E0u);
                group((w2 << 3) & 0xE0E0E0E0u);
                group(((w0 << 6) & 0xC0C0C0C0u) | ((w2 << 4) & 0x20202020u));
                group(((w1 << 6) & 0xC0C0C0C0u) | ((w2 << 5) & 0x20202020u));
            }
        }
        else if(!TwoAByte(layer, layer.cols))
        {
            const int8_t *w = layer.w + r * layer.cols;
            for(size_t c = 0; c < layer.cols; c += 4, p += 2 * kGroup)
            {
                uint32_t w4;
                memcpy(&w4, w + c, 4);
                uint32_t even = WidenBytes02(w4), odd = WidenBytes13(w4);
                s0 = MulAddPairs(even, p[0], s0);
                s1 = MulAddPairs(even, p[1], s1);
                s2 = MulAddPairs(even, p[2], s2);
                s3 = MulAddPairs(even, p[3], s3);
                s0 = MulAddPairs(odd, p[4], s0);
                s1 = MulAddPairs(odd, p[5], s1);
                s2 = MulAddPairs(odd, p[6], s2);
                s3 = MulAddPairs(odd, p[7], s3);
            }
        }
        else
        {
            const int8_t *w = layer.w + r * (layer.cols / 2);
            for(size_t c = 0; c < layer.cols; c += 8, p += 4 * kGroup)
            {
                uint32_t w8;
                memcpy(&w8, w + c / 2, 4);
                uint32_t high = w8 & 0xF0F0F0F0u, low = (w8 << 4) & 0xF0F0F0F0u;
                uint32_t even = WidenBytes02(high), odd = WidenBytes13(high);
                s0 = MulAddPairs(even, p[0], s0);
                s1 = MulAddPairs(even, p[1], s1);
                s2 = MulAddPairs(even, p[2], s2);
                s3 = MulAddPairs(even, p[3], s3);
                s0 = MulAddPairs(odd, p[4], s0);
                s1 = MulAddPairs(odd, p[5], s1);
                s2 = MulAddPairs(odd, p[6], s2);
                s3 = MulAddPairs(odd, p[7], s3);
                even = WidenBytes02(low);
                odd  = WidenBytes13(low);
                s0   = MulAddPairs(even, p[8], s0);
                s1   = MulAddPairs(even, p[9], s1);
                s2   = MulAddPairs(even, p[10], s2);
                s3   = MulAddPairs(even, p[11], s3);
                s0   = MulAddPairs(odd, p[12], s0);
                s1   = MulAddPairs(odd, p[13], s1);
                s2   = MulAddPairs(odd, p[14], s2);
                s3   = MulAddPairs(odd, p[15], s3);
            }
        }
        float scale = layer.scale[r], bias = layer.bias[r];
        y[r]                  = (float)(int32_t)s0 * (scale * from_whole[0]) + bias;
        y[layer.rows + r]     = (float)(int32_t)s1 * (scale * from_whole[1]) + bias;
        y[2 * layer.rows + r] = (float)(int32_t)s2 * (scale * from_whole[2]) + bias;
        y[3 * layer.rows + r] = (float)(int32_t)s3 * (scale * from_whole[3]) + bias;
    }
}

// y = w * x + bias for kGroup frames, for any big matrix: one (ApplyMatrix), or a
// low-rank pair, which takes each frame down to `rank` numbers and then up again.
inline void ApplyLinear(const Linear &layer, const float *x, float *y)
{
    if(layer.rank == 0)
    {
        ApplyMatrix(layer, x, y);
        return;
    }
    Linear down = {layer.down_scale, layer.down_bias, layer.down_w, layer.rank, layer.cols, layer.packed};
    Linear up   = {layer.scale, layer.bias, layer.w, layer.rows, layer.rank, layer.packed};
    down.three = up.three = layer.three;
    float  mid[kGroup * kWidth]; // rank is below kWidth
    ApplyMatrix(down, x, mid);
    ApplyMatrix(up, mid, y);
}

// Applies a layer to every frame of a clip, kGroup frames per pass. For each frame,
// `before` fills in the layer's input and `after` is handed its output.
// For layers that read at most kWidth numbers and write at most 3 * kWidth.
template <typename Before, typename After>
inline void ForEachFrame(const Linear &layer, size_t frames, Before before, After after)
{
    float in[kGroup * kWidth];
    float out[kGroup * 3 * kWidth];
    for(size_t t = 0; t < frames; t += kGroup)
    {
        // The last group may be short. Its unused slots hold zeros and their results are ignored.
        size_t n = frames - t < kGroup ? frames - t : kGroup;
        memset(in, 0, sizeof(in));
        for(size_t f = 0; f < n; f++) before(t + f, in + f * layer.cols);
        ApplyLinear(layer, in, out);
        for(size_t f = 0; f < n; f++) after(t + f, out + f * layer.rows);
    }
}

// Layer normalisation of one frame: shift to zero mean, scale to unit variance,
// then apply the per-channel weight and bias. x and y may be the same array.
inline void LayerNorm(const Norm &norm, const float *x, float *y)
{
    float mean = 0.0f;
    for(size_t c = 0; c < kWidth; c++) mean += x[c];
    mean /= kWidth;

    float variance = 0.0f;
    for(size_t c = 0; c < kWidth; c++) variance += (x[c] - mean) * (x[c] - mean);
    variance /= kWidth;

    float scale = 1.0f / sqrtf(variance + 1e-5f);
    for(size_t c = 0; c < kWidth; c++) y[c] = (x[c] - mean) * scale * norm.weight[c] + norm.bias[c];
}

// Scratch memory for one clip, carved out of two blocks of floats: a large one
// that can live in slow memory, and a small one that attention reads over and
// over for every frame, which is worth keeping in fast memory.
struct Workspace
{
    float *x;       // the stream the blocks keep updating: frames * kWidth
    float *a, *b, *c; // three more arrays of that size
    float *head_k;  // one attention head's keys: keys * kHeadWidth
    float *head_v;  // and its values
    float *weights; // attention weights of one frame over all keys
    size_t frames;
    size_t pool;    // how many frames read share one attention key and value
    size_t keys;    // how many keys that makes
    bool   whole;   // attention's products run on 16-bit whole numbers (AddAttention16) instead of floats
};

// How many attention keys a clip has when every `pool` neighbouring frames read share one.
constexpr size_t Keys(size_t frames, size_t pool) { return (frames + pool - 1) / pool; }

// How many floats each block of scratch memory needs: the large one for a clip of
// this many frames, the fast one for this many attention keys.
constexpr size_t LargeFloats(size_t frames) { return frames * 4 * kWidth; }
constexpr size_t FastFloats(size_t keys) { return keys * (2 * kHeadWidth + 1); }

// Lays a clip's Workspace out over the two blocks of scratch memory.
inline Workspace MakeWorkspace(float *large, float *fast, size_t frames, size_t pool = 1, bool whole = false)
{
    Workspace ws;
    ws.frames  = frames;
    ws.pool    = pool;
    ws.whole   = whole;
    ws.keys    = Keys(frames, pool);
    ws.x       = large;
    ws.a       = ws.x + frames * kWidth;
    ws.b       = ws.a + frames * kWidth;
    ws.c       = ws.b + frames * kWidth;
    ws.head_k  = fast;
    ws.head_v  = ws.head_k + ws.keys * kHeadWidth;
    ws.weights = ws.head_v + ws.keys * kHeadWidth;
    return ws;
}

// x += 0.5 * feed_forward(x) for every frame, kGroup frames at a time:
// normalise, widen to the module's hidden units (1024 before pruning), SiLU, back to 256.
inline void AddFeedForward(const FeedForward &ffn, const Workspace &ws)
{
    const size_t units = ffn.in.rows;
    float        normed[kGroup * kWidth];
    float        hidden[kGroup * kHidden];
    float        out[kGroup * kWidth];
    for(size_t t = 0; t < ws.frames; t += kGroup)
    {
        // The last group may be short. Its unused slots hold zeros and their results are ignored.
        size_t n = ws.frames - t < kGroup ? ws.frames - t : kGroup;
        memset(normed, 0, sizeof(normed));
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
}

// The convolution module on the whole clip: x += conv(x). Uses a and b, both
// turned on their side here: one channel's values for all frames sit together.
// The module has 256 channels unless some were pruned away.
inline void AddConvolution(const Block &block, const Workspace &ws)
{
    size_t       frames = ws.frames, channels = block.conv_out.cols;
    const size_t kernel = block.kernel, reach = kernel / 2; // how many frames a filter looks to each side

    // Step 1: per frame, normalise, widen to two numbers per channel, then let the second gate the
    // first (GLU)
    ForEachFrame(block.conv_in, frames,
                 [&](size_t t, float *in) { LayerNorm(block.conv_norm, ws.x + t * kWidth, in); },
                 [&](size_t t, const float *wide) {
                     for(size_t c = 0; c < channels; c++) ws.a[c * frames + t] = wide[c] * Sigmoid(wide[c + channels]);
                 });

    // Step 2: depthwise convolution. Each channel is filtered along time by its own taps (31, or fewer).
    // With a channel's frames side by side, every output is one short dot product over
    // memory that is already in the cache.
    for(size_t c = 0; c < channels; c++)
    {
        const float *taps = block.depthwise + c * kernel;
        const float *a    = ws.a + c * frames;
        float       *b    = ws.b + c * frames;
        for(size_t t = 0; t < frames; t++)
        {
            // Output t reads inputs t - reach to t + reach. Beyond the ends of the clip
            // the input counts as zero, so only the taps that land inside it are used.
            size_t first = t < reach ? reach - t : 0;
            size_t end   = t + reach < frames ? kernel : frames + reach - t;
            b[t]         = block.depthwise_bias[c] + Dot(taps + first, a + t + first - reach, end - first);
        }
    }

    // Step 3: group normalisation uses one mean and one variance over every channel and frame of the clip
    size_t count = ws.frames * channels;
    double sum = 0.0, squares = 0.0;
    for(size_t i = 0; i < count; i++)
    {
        sum += ws.b[i];
        squares += (double)ws.b[i] * ws.b[i];
    }
    float mean  = (float)(sum / count);
    float scale = 1.0f / sqrtf((float)(squares / count - (sum / count) * (sum / count)) + 1e-5f);

    // Step 4: per frame, normalise, SiLU, mix the channels back into 256 numbers, and add to the stream
    ForEachFrame(block.conv_out, frames,
                 [&](size_t t, float *in) {
                     for(size_t c = 0; c < channels; c++) in[c] = Silu((ws.b[c * frames + t] - mean) * scale * block.group_norm.weight[c] + block.group_norm.bias[c]);
                 },
                 [&](size_t t, const float *out) {
                     float *x = ws.x + t * kWidth;
                     for(size_t c = 0; c < kWidth; c++) x[c] += out[c];
                 });
}

// Self-attention on the whole clip: x += attention(x). Every frame looks at
// every frame, in independent heads of 16 numbers each: 16 heads unless some were
// pruned away. Uses a, b and c.
// With ws.pool above 1 a frame looks at averages of that many neighbouring frames read
// instead, which divides the work that grows with the square of the clip length.
inline void AddAttention(const Block &block, const Workspace &ws)
{
    float       *q = ws.a, *k = ws.b, *v = ws.c;
    const size_t inner = block.attn_out.cols, heads = inner / kHeadWidth; // inner: all heads' numbers for one frame

    // Step 1: per frame, normalise, then one matrix gives the query, the key and the value
    ForEachFrame(block.attn_in, ws.frames,
                 [&](size_t t, float *in) { LayerNorm(block.attn_norm, ws.x + t * kWidth, in); },
                 [&](size_t t, const float *qkv) {
                     memcpy(q + t * kWidth, qkv, inner * sizeof(float));
                     memcpy(k + t * kWidth, qkv + inner, inner * sizeof(float));
                     memcpy(v + t * kWidth, qkv + 2 * inner, inner * sizeof(float));
                 });

    // Step 2: one head at a time. The head's result for a frame overwrites that frame's query,
    // which is no longer needed
    const float  query_scale = 1.0f / sqrtf((float)kHeadWidth);
    const size_t keys = ws.keys, last = keys - 1;
    const float  last_share = (float)(ws.frames - last * ws.pool) / (float)ws.pool; // below 1 when the last key stands for fewer frames
    for(size_t h = 0; h < heads; h++)
    {
        // Gather this head's keys and values so the loops below read memory in order.
        // A key is the average of the keys of ws.pool neighbouring frames read, and likewise a value.
        // Keys are kept one after another. Values are turned on their side: every key's
        // first number, then every key's second, and so on.
        for(size_t g = 0; g < keys; g++)
        {
            size_t first = g * ws.pool, count = ws.frames - first < ws.pool ? ws.frames - first : ws.pool;
            float  share = 1.0f / (float)count;
            for(size_t d = 0; d < kHeadWidth; d++)
            {
                float key = k[first * kWidth + h * kHeadWidth + d], value = v[first * kWidth + h * kHeadWidth + d];
                for(size_t s = first + 1; s < first + count; s++)
                {
                    key += k[s * kWidth + h * kHeadWidth + d];
                    value += v[s * kWidth + h * kHeadWidth + d];
                }
                ws.head_k[g * kHeadWidth + d] = key * share;
                ws.head_v[d * keys + g]       = value * share;
            }
        }
        for(size_t t = 0; t < ws.frames; t++)
        {
            float *query = q + t * kWidth + h * kHeadWidth;
            float  scaled[kHeadWidth];
            for(size_t d = 0; d < kHeadWidth; d++) scaled[d] = query[d] * query_scale;

            // How well this frame's query matches every key
            float best = -INFINITY;
            for(size_t g = 0; g < keys; g++)
            {
                ws.weights[g] = Dot(scaled, ws.head_k + g * kHeadWidth, kHeadWidth);
                best          = fmaxf(best, ws.weights[g]);
            }

            // Softmax turns the matches into weights that add up to 1. A last key that
            // stands for fewer frames than the others counts for that much less.
            float total = 0.0f;
            for(size_t g = 0; g < last; g++)
            {
                ws.weights[g] = ExpOfNegative(ws.weights[g] - best);
                total += ws.weights[g];
            }
            ws.weights[last] = ExpOfNegative(ws.weights[last] - best) * last_share;
            total += ws.weights[last];

            // The head's result is that weighted mix of every key's value
            for(size_t d = 0; d < kHeadWidth; d++) query[d] = Dot(ws.weights, ws.head_v + d * keys, keys) / total;
        }
    }

    // Step 3: per frame, mix the heads back into 256 numbers and add to the stream
    ForEachFrame(block.attn_out, ws.frames,
                 [&](size_t t, float *in) { memcpy(in, q + t * kWidth, inner * sizeof(float)); },
                 [&](size_t t, const float *out) {
                     float *x = ws.x + t * kWidth;
                     for(size_t c = 0; c < kWidth; c++) x[c] += out[c];
                 });
}

// Rows first to first + count of a layer, as a layer of its own.
// A low-rank pair's rows are those of its up matrix, rank weights each; its down
// matrix stays whole and is shared by every part.
inline Linear Rows(const Linear &layer, size_t first, size_t count)
{
    size_t width = layer.rank ? layer.rank : layer.cols;
    Linear part  = layer;
    part.scale   = layer.scale + first;
    part.bias    = layer.bias + first;
    part.w       = layer.w + first * RowBytes(layer, width);
    part.rows    = count;
    return part;
}

const size_t kPowerSteps = 1024;           // table entries for each halving of an attention weight
const size_t kPairs      = kHeadWidth / 2; // a head's 16 numbers, two to a word

// 32767 * 2^(-i / 1024) for i below 1024: the attention weight, in 15 bits, of a key
// whose match lies i steps of ln(2) / 1024 below the best one. Filled on first use,
// with arithmetic both machines share.
inline const uint16_t *PowerTable()
{
    static uint16_t table[kPowerSteps];
    static bool     filled = false;
    if(!filled)
    {
        for(size_t i = 0; i < kPowerSteps; i++) table[i] = (uint16_t)RoundToInt(32767.0f * ExpOfNegative(-(float)i * (0.693147181f / kPowerSteps)));
        filled = true;
    }
    return table;
}

// Two numbers rounded to whole numbers and packed into one word, 16 bits each, as MulAddPairs reads them.
inline uint32_t PackPair(float low, float high) { return (uint16_t)RoundToInt(low) | ((uint32_t)(uint16_t)RoundToInt(high) << 16); }

// A 64-bit whole number as a float, in steps both machines round the same way.
inline float LongToFloat(int64_t v) { return (float)(int32_t)(v >> 32) * 4294967296.0f + (float)(uint32_t)v; }

// gap * mantissa / 2^shift, cut off at what 32 bits hold.
inline uint32_t Steps(uint32_t gap, uint32_t mantissa, uint32_t shift)
{
    if(shift >= 64) return 0;
    uint64_t steps = ((uint64_t)gap * mantissa) >> shift;
    return steps > 0xffffffffu ? 0xffffffffu : (uint32_t)steps;
}

// The same attention as AddAttention, arranged for the board's speed. Two things differ.
//
// Keys and values are computed once per key: the frames a key stands for are
// averaged first and go through the matrix once. AddAttention sends every frame
// through and averages after. The matrix is linear, so only the rounding differs.
//
// The products between frames and keys run on 16-bit whole numbers, two products
// per instruction, and the exponential comes from a table. For each head the keys
// are scaled so that the largest fills 14 bits, the values so that the largest fills
// 15, and each frame's query to 14 bits. Then, for one frame and one head:
//   its match with a key   16 products of 14-bit numbers, whose sum fits 32 bits
//   the key's weight       15 bits: 32767 for the best match, halved for every ln(2)
//                          that a key's match lies below the best
//   the head's result      for each of its 16 numbers, the keys' values times their
//                          weights, summed in 64 bits, over the sum of the weights
// A key more than 15 halvings below the best gets no weight, where AddAttention
// gives it less than 1 part in 32768.
// Uses a, b and c, and the fast scratch memory as whole numbers.
inline void AddAttention16(const Block &block, const Workspace &ws)
{
    static_assert(kPairs == 8, "the match below is written out for 8 pairs");
    const size_t frames = ws.frames, keys = ws.keys, pool = ws.pool, last = keys - 1, half = (keys + 1) / 2;
    const size_t inner = block.attn_out.cols, heads = inner / kHeadWidth; // inner: all heads' numbers for one frame
    float       *q = ws.a, *sums = ws.b, *k = ws.c, *v = ws.b;

    // Step 1: per frame, normalise, compute the query, and add the normalised frame to its key's sum
    memset(sums, 0, keys * kWidth * sizeof(float));
    ForEachFrame(Rows(block.attn_in, 0, inner), frames,
                 [&](size_t t, float *in) {
                     LayerNorm(block.attn_norm, ws.x + t * kWidth, in);
                     float *sum = sums + (t / pool) * kWidth;
                     for(size_t c = 0; c < kWidth; c++) sum[c] += in[c];
                 },
                 [&](size_t t, const float *query) { memcpy(q + t * kWidth, query, inner * sizeof(float)); });

    // Step 2: per key, the average of its frames gives the key and the value. A value
    // takes the place of the sum it came from, which by then has been read.
    ForEachFrame(Rows(block.attn_in, inner, 2 * inner), keys,
                 [&](size_t g, float *in) {
                     float share = 1.0f / (float)(frames - g * pool < pool ? frames - g * pool : pool);
                     for(size_t c = 0; c < kWidth; c++) in[c] = sums[g * kWidth + c] * share;
                 },
                 [&](size_t g, const float *key_value) {
                     memcpy(k + g * kWidth, key_value, inner * sizeof(float));
                     memcpy(v + g * kWidth, key_value + inner, inner * sizeof(float));
                 });

    // Step 3: one head at a time. The head's result for a frame overwrites that frame's query.
    uint32_t       *key_pairs    = (uint32_t *)ws.head_k;           // each key's 16 numbers
    uint32_t       *value_pairs  = key_pairs + keys * kPairs;       // for each of the head's 16 numbers, every key's value, two keys to a word
    uint32_t       *weight_pairs = value_pairs + kHeadWidth * half; // every key's weight, two keys to a word
    int32_t        *matches      = (int32_t *)(weight_pairs + half);
    const uint16_t *powers       = PowerTable();
    const float     query_scale  = 1.0f / sqrtf((float)kHeadWidth);
    const uint32_t  last_share   = (uint32_t)RoundToInt(32768.0f * (float)(frames - last * pool) / (float)pool); // below 32768 when the last key stands for fewer frames
    for(size_t h = 0; h < heads; h++)
    {
        // Step 3a: this head's keys and values as whole numbers
        const float *head_k = k + h * kHeadWidth, *head_v = v + h * kHeadWidth;
        float        key_peak = 1e-20f, value_peak = 1e-20f; // not zero, so nothing divides by zero
        for(size_t g = 0; g < keys; g++)
            for(size_t d = 0; d < kHeadWidth; d++)
            {
                key_peak   = fmaxf(key_peak, fabsf(head_k[g * kWidth + d]));
                value_peak = fmaxf(value_peak, fabsf(head_v[g * kWidth + d]));
            }
        const float key_to_whole = 8191.0f / key_peak, value_to_whole = 32767.0f / value_peak;
        for(size_t g = 0; g < keys; g++)
            for(size_t j = 0; j < kPairs; j++)
                key_pairs[g * kPairs + j] = PackPair(head_k[g * kWidth + 2 * j] * key_to_whole, head_k[g * kWidth + 2 * j + 1] * key_to_whole);
        for(size_t d = 0; d < kHeadWidth; d++)
            for(size_t p = 0; p < half; p++)
                value_pairs[d * half + p] = PackPair(head_v[2 * p * kWidth + d] * value_to_whole, 2 * p + 1 < keys ? head_v[(2 * p + 1) * kWidth + d] * value_to_whole : 0.0f);

        for(size_t t = 0; t < frames; t++)
        {
            // Step 3b: the frame's query as 14-bit whole numbers
            float *query      = q + t * kWidth + h * kHeadWidth;
            float  query_peak = 1e-20f;
            for(size_t d = 0; d < kHeadWidth; d++) query_peak = fmaxf(query_peak, fabsf(query[d]));
            const float to_whole = 8191.0f / query_peak;
            uint32_t    query_pairs[kPairs];
            for(size_t j = 0; j < kPairs; j++) query_pairs[j] = PackPair(query[2 * j] * to_whole, query[2 * j + 1] * to_whole);

            // Step 3c: its match with every key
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

            // Step 3d: every key's weight. One unit of a match is worth this many table
            // steps, a number far below 1. Its float bits are taken apart into
            // mantissa / 2^shift, so that a match becomes steps by one multiply and one shift.
            float    steps_per_unit = (query_peak / 8191.0f) * (key_peak / 8191.0f) * query_scale * ((float)kPowerSteps / 0.693147181f);
            uint32_t bits;
            memcpy(&bits, &steps_per_unit, sizeof(bits));
            const uint32_t mantissa = ((bits & 0x007fffff) | 0x00800000) << 8;
            const int32_t  shift    = 158 - (int32_t)(bits >> 23); // steps_per_unit = mantissa / 2^shift
            const bool     fine     = shift >= 32;                 // true unless the matches are thousands apart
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

            // Step 3e: the head's result is that weighted mix of every key's value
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

    // Step 4: per frame, mix the heads back into 256 numbers and add to the stream
    ForEachFrame(block.attn_out, frames,
                 [&](size_t t, float *in) { memcpy(in, q + t * kWidth, inner * sizeof(float)); },
                 [&](size_t t, const float *out) {
                     float *x = ws.x + t * kWidth;
                     for(size_t c = 0; c < kWidth; c++) x[c] += out[c];
                 });
}

// How long each kind of stage took over a whole run, in timer ticks.
struct StageTicks
{
    uint64_t feed_forward = 0, convolution = 0, attention = 0, output = 0;
};

// Adds the ticks since *last to *total and restarts the lap. Does nothing without a clock.
inline void Lap(uint32_t (*now)(), uint32_t *last, uint64_t *total)
{
    if(!now) return;
    uint32_t t = now();
    *total += (uint32_t)(t - *last);
    *last = t;
}

// Copies the input into the stream: each frame is 252 CQT bins followed by 4 zeros.
// A frame's bins start every `stride` floats in features.
inline void LoadFeatures(const float *features, size_t stride, const Workspace &ws)
{
    for(size_t t = 0; t < ws.frames; t++)
    {
        float *x = ws.x + t * kWidth;
        memcpy(x, features + t * stride, kBins * sizeof(float));
        for(size_t c = kBins; c < kWidth; c++) x[c] = 0.0f;
    }
}

// An attention module with no heads left adds the same numbers to every frame: its
// readout's bias, the mean of what the module added before it was taken out.
inline void AddBiasOnly(const Linear &readout, const Workspace &ws)
{
    for(size_t t = 0; t < ws.frames; t++)
    {
        float *x = ws.x + t * kWidth;
        for(size_t c = 0; c < kWidth; c++) x[c] += readout.bias[c];
    }
}

// Runs one block on the stream. With a clock, adds each stage's time to ticks.
inline void RunBlock(const Block &block, const Workspace &ws, uint32_t (*now)() = nullptr, StageTicks *ticks = nullptr)
{
    StageTicks unused;
    if(!ticks) ticks = &unused;
    uint32_t last = now ? now() : 0;
    AddFeedForward(block.ffn1, ws);
    Lap(now, &last, &ticks->feed_forward);
    AddConvolution(block, ws);
    Lap(now, &last, &ticks->convolution);
    if(block.attn_out.cols == 0)
        AddBiasOnly(block.attn_out, ws);
    else if(ws.whole)
        AddAttention16(block, ws);
    else
        AddAttention(block, ws);
    Lap(now, &last, &ticks->attention);
    AddFeedForward(block.ffn2, ws);
    for(size_t t = 0; t < ws.frames; t++) LayerNorm(block.final_norm, ws.x + t * kWidth, ws.x + t * kWidth);
    Lap(now, &last, &ticks->feed_forward);
}

// Turns the stream into the model's scores: frames * kScores floats.
inline void RunOutput(const Model &model, const Workspace &ws, float *scores)
{
    ForEachFrame(model.output, ws.frames,
                 [&](size_t t, float *in) { memcpy(in, ws.x + t * kWidth, kWidth * sizeof(float)); },
                 [&](size_t t, const float *out) { memcpy(scores + t * kScores, out, kScores * sizeof(float)); });
}

// Runs the whole network on a clip. features holds one frame every `stride`
// floats, and the model reads the first kBins of each. The front end keeps more
// bins per frame than the model reads, so a caller can point at a frame's bin 18
// for the music as it is, or 3 bins higher or lower for each semitone it wants
// the music moved by.
// pool is how many frames read share one attention key and value: 1 is the network
// as it was trained, and more is an approximation that costs less on long clips.
// large must hold LargeFloats(frames) floats and fast FastFloats(Keys(frames, pool)).
// With prints, the fingerprint of the stream after each block is stored there
// (kBlocks of them), so two machines can be checked for computing the same numbers.
// With whole, attention's products run on 16-bit whole numbers (AddAttention16).
inline void RunModel(const Model &model, const float *features, size_t frames, float *scores, float *large, float *fast,
                     size_t pool = 1, uint32_t (*now)() = nullptr, StageTicks *ticks = nullptr, uint32_t *prints = nullptr, bool whole = false,
                     size_t stride = kBins)
{
    StageTicks unused;
    if(!ticks) ticks = &unused;
    Workspace ws = MakeWorkspace(large, fast, frames, pool, whole);
    LoadFeatures(features, stride, ws);
    for(size_t i = 0; i < kBlocks; i++)
    {
        RunBlock(model.blocks[i], ws, now, ticks);
        if(prints) prints[i] = Fingerprint(ws.x, frames * kWidth * sizeof(float));
    }
    uint32_t last = now ? now() : 0;
    RunOutput(model, ws, scores);
    Lap(now, &last, &ticks->output);
}
