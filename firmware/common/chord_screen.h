#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "util/oled_fonts.h" // libDaisy's fonts: a table of pixels for each letter, with no other code

// What the Daisy Pod's screen shows, on a Pod that has one: a 0.96 inch OLED of 128 by 64 pixels
// (screen_i2c.h says how it is wired and sends the picture). The board and the laptop share this
// file: tools/laptop/chord_screen.cpp prints every chord of a model's table as the screen writes
// it, and draws a picture as rows of text.
//
// The screen has three places. A small line at the top names the model. The middle says what the
// board is doing, or, while it names chords live, the chord sounding now in large letters. A small
// line at the bottom adds a detail: the length of the clip or of the live window, the two knobs'
// positions while either is off the middle, or that the input is quiet.
//
// A chord is written as the app writes it (chordText in tools/app/page/app.js), with # and b for
// the sharp and the flat: the root, the kind, and a bass note after a slash. The model's C:maj is
// C, F:min7 is Fm7, B:hdim7 is Bm7b5, G:sus4(b7) is G7sus4 and C:maj/3 is C/E. "No chord" is the
// model's N. The longest name has 7 letters, F#7sus4, and the large font fits 8 across.

const size_t kScreenWide = 128, kScreenHigh = 64;
const size_t kScreenPages = kScreenHigh / 8;
const size_t kScreenText  = 24; // room for one line of the screen: the small font fits 18 letters across

// The picture, one bit for each pixel, in the order the screen takes it: 8 pages of 8 rows, from
// the top. A page is 128 bytes, one for each column, the top pixel in the lowest bit.
struct Screen
{
    uint8_t pixels[kScreenPages * kScreenWide];
};

// Writes text into the picture with its top left corner at x, y. What falls outside is left out.
// A font holds one 16-bit number for each row of a letter, the leftmost pixel in the highest bit.
inline void DrawText(Screen &screen, int x, int y, const char *text, const FontDef &font)
{
    for(; *text; text++, x += font.FontWidth)
    {
        if(*text < 32 || *text > 126) continue; // the fonts hold these characters only
        for(int row = 0; row < font.FontHeight; row++)
        {
            const uint16_t bits = font.data[(*text - 32) * font.FontHeight + row];
            for(int col = 0; col < font.FontWidth; col++)
            {
                const int px = x + col, py = y + row;
                if(!((bits << col) & 0x8000) || px < 0 || py < 0 || px >= (int)kScreenWide || py >= (int)kScreenHigh) continue;
                screen.pixels[(py / 8) * kScreenWide + px] |= 1 << (py % 8);
            }
        }
    }
}

// Draws the three places, each centred: the top line, the middle in the font given, the bottom line.
// The two lines are 10 rows high, which leaves the middle 44. Large letters are 26 rows high and
// stand in rows 19 to 44, so a new chord changes 4 of the 8 pages.
inline void DrawScreen(Screen &screen, const char *top, const char *middle, const FontDef &font, const char *bottom)
{
    memset(screen.pixels, 0, sizeof(screen.pixels));
    const FontDef &line = Font_7x10;
    const int      band = kScreenHigh - 2 * line.FontHeight; // the rows between the two lines
    DrawText(screen, ((int)kScreenWide - (int)strlen(top) * line.FontWidth) / 2, 0, top, line);
    DrawText(screen, ((int)kScreenWide - (int)strlen(middle) * font.FontWidth) / 2, line.FontHeight + (band - font.FontHeight) / 2, middle, font);
    DrawText(screen, ((int)kScreenWide - (int)strlen(bottom) * line.FontWidth) / 2, kScreenHigh - line.FontHeight, bottom, line);
}

// The note a step of the scale above a root, spelled from the root's letter: the third of C# is
// E#, and the flat third of Bb is Db. `step` is as the model writes a bass: 3, b3, 5, 2 or b7.
inline void WriteBassNote(const char *root, const char *step, char *out)
{
    static const char kLetters[]  = "CDEFGAB";
    static const int  kNatural[7] = {0, 2, 4, 5, 7, 9, 11}; // semitones above C of each letter, and of each step of a major scale above its root
    int               lowered     = 0;
    for(; *step == 'b' || *step == '#'; step++) lowered += *step == 'b' ? 1 : -1;
    const int   number = atoi(step);
    const char *found  = strchr(kLetters, root[0]);
    if(number < 1 || !found || !root[0])
    {
        out[0] = '\0';
        return;
    }
    const int letter = (int)(found - kLetters);
    const int pitch  = kNatural[letter] + (root[1] == '#') - (root[1] == 'b');
    const int named  = (letter + number - 1) % 7;                // the letter that many steps up
    const int up     = kNatural[(number - 1) % 7] - lowered;     // semitones above the root
    const int off    = ((pitch + up - kNatural[named]) % 12 + 12) % 12; // how far the note is from that letter's natural
    snprintf(out, 4, "%c%s", kLetters[named], off == 1 ? "#" : off == 11 ? "b" : off == 2 ? "##" : off == 10 ? "bb" : "");
}

// A chord of the decoder's table as the screen writes it. `out` has room for kScreenText characters.
inline void WriteChordName(const char *label, char *out)
{
    // The kinds the screen writes differently from the model. Any other kind is written as the model prints it.
    static const char *const kKinds[][2] = {{"maj", ""}, {"min", "m"}, {"min7", "m7"}, {"min9", "m9"}, {"hdim7", "m7b5"}, {"sus4(b7)", "7sus4"}};
    const char *colon = strchr(label, ':');
    if(!colon)
    {
        snprintf(out, kScreenText, "%s", strcmp(label, "N") == 0 ? "No chord" : label);
        return;
    }
    char        root[4] = "", kind[16] = "", bass[4] = "";
    const char *slash   = strchr(colon, '/');
    snprintf(root, sizeof(root), "%.*s", (int)(colon - label), label);
    snprintf(kind, sizeof(kind), "%.*s", (int)((slash ? slash : colon + strlen(colon)) - colon - 1), colon + 1);
    const char *written = kind;
    for(const auto &pair : kKinds)
        if(strcmp(kind, pair[0]) == 0) written = pair[1];
    if(slash) WriteBassNote(root, slash + 1, bass);
    snprintf(out, kScreenText, "%s%s%s%s", root, written, slash ? "/" : "", bass);
}

// The model as the README names it, from what its file says: TinyChord and the megabytes of its
// weights, one decimal from 1 MB up and two below, as the app does (titled in app.js). A model that
// reads every frame is ChordFormer as its authors released it: every TinyChord model reads every 4th.
inline void WriteModelName(size_t model_bytes, size_t step, char *out)
{
    if(step == 1)
        snprintf(out, kScreenText, "ChordFormer");
    else if(model_bytes >= 1000000)
        snprintf(out, kScreenText, "TinyChord-%d.%dMB", (int)((model_bytes + 50000) / 1000000), (int)((model_bytes + 50000) / 100000 % 10));
    else
        snprintf(out, kScreenText, "TinyChord-%d.%02dMB", (int)((model_bytes + 5000) / 1000000), (int)((model_bytes + 5000) / 10000 % 100));
}

// The bottom line while live chords run: the length of the window the chords are named from.
inline void WriteWindow(float seconds, char *out)
{
    snprintf(out, kScreenText, "%d s window", (int)(seconds + 0.5f));
}

// The bottom line when one of the Pod's two knobs is off the middle: both positions (chord_knobs.h).
inline void WriteKnobs(int change, int seventh, char *out)
{
    snprintf(out, kScreenText, "change %+d  7th %+d", change, seventh);
}
