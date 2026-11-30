#pragma once
#include <cstddef>
#include <cstdint>

#include "decoder.h"

// What the Daisy Pod's two lights show for a chord, while it names chords live.
// The board and the laptop share this file: tools/laptop/chord_lights.cpp prints the
// whole table, and the board prints a "lights" line for the chord it shows.
//
// Light 1 is the root. The twelve roots go round the colour wheel by fifths, so
// the root a fifth away is the neighbouring colour:
//   C red, G orange, D yellow, A lime, E green, B spring green,
//   F# cyan, C# azure, Ab blue, Eb violet, Bb magenta, F rose.
// A ii-V-I steps through three neighbours: D yellow, G orange, C red.
//
// Light 2 is the triad: major yellow, minor blue, sus4 green, sus2 cyan,
// diminished red, augmented magenta.
//
// The seventh is a short blink of light 2, once every kBlinkEvery ms: a bright
// one (white) for a major seventh, a dark one for a flat seventh, two dark ones
// for a diminished seventh. A steady light 2 is a chord with no seventh.
//
// "No chord" is both lights off.

// A colour is three levels, each 0 to kLightFull. The board shows a level by
// switching the pin 1,000 times a second: level L is on for L of every
// kLightFull switches, which is 125 cycles a second at 8 and too fast to see.
const uint8_t kLightFull = 8;
// The weaker colour of a mixed hue such as orange. 3 of 8 and not 4, because the
// eye sees half the light as more than half as bright. Not yet tuned by eye.
const uint8_t kLightPart = 3;
// The seventh's blink, in ms. Chosen to be seen at least once while a chord of a
// second is shown, and short enough to leave the triad's colour readable. Not
// yet tuned by eye.
const uint32_t kBlinkEvery = 800;
const uint32_t kBlinkLasts = 90;

const size_t kSeventhHead = 2; // which of the six heads says the seventh: 0 none, 1 major, 2 flat, 3 diminished

struct Light
{
    uint8_t red, green, blue;
};

struct ChordLights
{
    Light   root;    // light 1
    Light   triad;   // light 2, between blinks
    uint8_t seventh; // the seventh head's class, which sets light 2's blink
};

// The lights for one chord of the decoder's table. The first head's class is 0
// for "no chord", then 12 roots from C for each triad in the order major, minor,
// sus4, sus2, diminished, augmented.
inline ChordLights LightsOf(const Chord &chord)
{
    const uint8_t      F = kLightFull, P = kLightPart;
    static const Light kWheel[12] = {{F, 0, 0}, {F, P, 0}, {F, F, 0}, {P, F, 0}, {0, F, 0}, {0, F, P},
                                     {0, F, F}, {0, P, F}, {0, 0, F}, {P, 0, F}, {F, 0, F}, {F, 0, P}};
    static const Light kTriads[6] = {{F, F, 0}, {0, 0, F}, {0, F, 0}, {0, F, F}, {F, 0, 0}, {F, 0, F}};
    ChordLights        lights     = {{0, 0, 0}, {0, 0, 0}, 0};
    if(chord.wanted[0] <= 0) return lights;
    const size_t root = (chord.wanted[0] - 1) % 12, triad = (chord.wanted[0] - 1) / 12;
    lights.root    = kWheel[root * 7 % 12]; // 7 semitones is a fifth, so each fifth is one step round the wheel
    lights.triad   = kTriads[triad];
    lights.seventh = chord.wanted[kSeventhHead] > 0 ? (uint8_t)chord.wanted[kSeventhHead] : 0;
    return lights;
}

// Light 2 at `ms` milliseconds: the triad's colour, or the seventh's blink.
inline Light TriadLightAt(const ChordLights &lights, uint32_t ms)
{
    const uint32_t at    = ms % kBlinkEvery;
    const bool     first = at < kBlinkLasts, second = at >= 2 * kBlinkLasts && at < 3 * kBlinkLasts;
    if(lights.seventh == 1 && first) return {kLightFull, kLightFull, kLightFull};
    if(lights.seventh == 2 && first) return {0, 0, 0};
    if(lights.seventh == 3 && (first || second)) return {0, 0, 0};
    return lights.triad;
}
