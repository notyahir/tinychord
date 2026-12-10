#pragma once
#include <cmath>

#include "decoder.h"

// The Daisy Pod's two knobs, while the board names live chords by itself. Neither changes
// the network: both act on the decoder (decoder.h), the step that turns the network's
// scores into chords. firmware/chordformer/README.md has what each position does to the
// chords, as measured on a laptop. The board and the laptop share this file:
// tools/laptop/run_clips.cpp takes the same two positions, for the app.
//
// Knob 1 is how readily the chord changes: the decoder's change penalty. Turned up, a new
// chord needs less of a lead to take over, and the name follows the sound more closely and
// flickers more. Turned down, a chord is held longer.
//
// Knob 2 is how readily a seventh is named: the decoder's seventh bonus. Turned up, a
// seventh chord wins when it fits nearly as well as the triad. Turned down, triads win.
//
// Each knob has 11 positions, -5 to +5. In the middle position, 0, the decoder runs with
// the values it has for every clip the laptop sends, so the chords are the same.

const int   kKnobSteps = 5;     // positions each side of the middle
const float kKnobHold  = 0.15f; // of a position: how far past a boundary a knob must turn before its position changes
// Knob 1: the change penalty at each position, -5 to +5, before it is divided by the model's
// step. The middle is the decoder's own, kChangePenalty. At +5 a change of chord costs nothing.
const float kPenalties[2 * kKnobSteps + 1] = {240.0f, 160.0f, 100.0f, 70.0f, 45.0f, kChangePenalty, 15.0f, 7.5f, 3.0f, 1.0f, 0.0f};
// Knob 2: the seventh bonus at each position, -5 to +5. The steps are finer near the middle,
// where a small bonus already changes how often a seventh is named.
const float kBonuses[2 * kKnobSteps + 1] = {-5.0f, -3.0f, -2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, 3.0f, 5.0f};

// A knob's position, -kKnobSteps to +kKnobSteps, from how far it is turned, 0 to 1. `last`
// is the position it had before: a knob that rests on the boundary between two positions
// keeps that one, so the position does not jump back and forth.
inline int KnobPosition(float turned, int last)
{
    const float at      = (turned - 0.5f) * 2.0f * kKnobSteps; // -5 to +5
    int         nearest = (int)lroundf(at);
    if(nearest > kKnobSteps) nearest = kKnobSteps;
    if(nearest < -kKnobSteps) nearest = -kKnobSteps;
    if(nearest != last && fabsf(at - (float)last) < 0.5f + kKnobHold) return last;
    return nearest;
}

// The change penalty for a position of knob 1, before it is divided by the model's step.
inline float PenaltyAt(int position)
{
    return kPenalties[position + kKnobSteps];
}

// The seventh bonus for a position of knob 2.
inline float BonusAt(int position)
{
    return kBonuses[position + kKnobSteps];
}
