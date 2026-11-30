#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "chordformer.h"

// Ways of comparing the network's results with a reference. Used by the board
// program and by the laptop check, so both report the same things.

// Returns the largest gap between two arrays.
inline float LargestDifference(const float *ours, const float *theirs, size_t n)
{
    float gap = 0.0f;
    for(size_t i = 0; i < n; i++) gap = fmaxf(gap, fabsf(ours[i] - theirs[i]));
    return gap;
}

// Returns the position of the largest of n values.
inline size_t Best(const float *values, size_t n)
{
    size_t best = 0;
    for(size_t i = 1; i < n; i++)
        if(values[i] > values[best]) best = i;
    return best;
}

// Counts the frames where every head picks the same class as the reference.
// Each frame holds `width` scores, split into heads of the given sizes.
inline size_t AgreeingFrames(const float *ours, const float *theirs, size_t frames, size_t width, const uint32_t *head_sizes)
{
    size_t agreeing = 0;
    for(size_t t = 0; t < frames; t++)
    {
        bool   same   = true;
        size_t offset = 0;
        for(size_t h = 0; h < kHeadCount; h++)
        {
            if(Best(ours + t * width + offset, head_sizes[h]) != Best(theirs + t * width + offset, head_sizes[h])) same = false;
            offset += head_sizes[h];
        }
        if(same) agreeing++;
    }
    return agreeing;
}

// Counts the frames where two lists of chord picks name the same chord.
inline size_t SamePicks(const uint16_t *ours, const uint16_t *theirs, size_t frames)
{
    size_t same = 0;
    for(size_t t = 0; t < frames; t++)
        if(ours[t] == theirs[t]) same++;
    return same;
}
