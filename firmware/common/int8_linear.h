#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

// Multiplies with 8-bit weights. This file compiles for the board and for the
// laptop, and both must give the same numbers.

// The board has an instruction, SMLAD, that multiplies two pairs of 16-bit
// numbers and adds both products to a sum. The laptop does the same in plain C.
// SMLALD is the same with a 64-bit sum, for sums that outgrow 32 bits.
#ifdef __arm__
inline uint32_t MulAddPairs(uint32_t a, uint32_t b, uint32_t sum) { return __SMLAD(a, b, sum); }
inline uint64_t MulAddPairsLong(uint32_t a, uint32_t b, uint64_t sum) { return __SMLALD(a, b, sum); }
inline uint32_t WidenBytes02(uint32_t v) { return __SXTB16(v); }
inline uint32_t WidenBytes13(uint32_t v) { return __SXTB16(__ROR(v, 8)); }
#else
inline uint32_t MulAddPairs(uint32_t a, uint32_t b, uint32_t sum)
{
    int32_t low  = (int32_t)(int16_t)(a & 0xffff) * (int32_t)(int16_t)(b & 0xffff);
    int32_t high = (int32_t)(int16_t)(a >> 16) * (int32_t)(int16_t)(b >> 16);
    return sum + (uint32_t)low + (uint32_t)high;
}
inline uint64_t MulAddPairsLong(uint32_t a, uint32_t b, uint64_t sum)
{
    int64_t low  = (int32_t)(int16_t)(a & 0xffff) * (int32_t)(int16_t)(b & 0xffff);
    int64_t high = (int32_t)(int16_t)(a >> 16) * (int32_t)(int16_t)(b >> 16);
    return sum + (uint64_t)low + (uint64_t)high;
}
inline uint32_t WidenBytes02(uint32_t v)
{
    uint32_t low  = (uint16_t)(int16_t)(int8_t)(v & 0xff);
    uint32_t high = (uint16_t)(int16_t)(int8_t)((v >> 16) & 0xff);
    return low | (high << 16);
}
inline uint32_t WidenBytes13(uint32_t v) { return WidenBytes02(v >> 8); }
#endif

const size_t kMaxCols = 1024; // the most columns a matrix here has: the feed-forward's hidden width

// A 32-bit fingerprint of a block of bytes (FNV-1a), for comparing results
// between the board and the laptop by eye.
inline uint32_t Fingerprint(const void *bytes, size_t n, uint32_t hash = 2166136261u)
{
    const uint8_t *p = (const uint8_t *)bytes;
    for(size_t i = 0; i < n; i++) hash = (hash ^ p[i]) * 16777619u;
    return hash;
}
