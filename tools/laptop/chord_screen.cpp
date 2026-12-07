// Prints what the Daisy Pod's screen writes for the chords of a model's table, from the board's own code
// (firmware/common/chord_screen.h). Each line is the "screen" line the board prints for that chord, so the
// two can be compared word for word. With no chord named, every chord of the table is printed.
//
// With --draw it prints one picture of the screen instead, as 64 rows of 128 characters, # for a lit
// pixel: the picture for a chord while live chords run, with the window's length under it (--window
// SECONDS, 5 if not given), or for a word and a detail ("Ready" "").
//
// It needs libDaisy for its fonts, which the board uses too (LIBDAISY is where libDaisy is):
//   c++ -std=c++14 -O2 -I $LIBDAISY/src -o /tmp/chord_screen -x c++ tools/laptop/chord_screen.cpp $LIBDAISY/src/util/oled_fonts.c
//   /tmp/chord_screen models/distilled_every4/data.bin [CHORD ...]
//   /tmp/chord_screen models/distilled_every4/data.bin --window 5 --draw C:maj7
//   /tmp/chord_screen models/distilled_every4/data.bin --draw Ready ""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../../firmware/common/chord_screen.h"
#include "../../firmware/common/data_file.h"
#include "../../firmware/common/decoder.h"

// Reads a whole file into memory that starts on a 4-byte boundary.
std::vector<uint32_t> ReadFile(const char *path)
{
    FILE *file = fopen(path, "rb");
    if(!file)
    {
        fprintf(stderr, "cannot open %s\n", path);
        exit(1);
    }
    fseek(file, 0, SEEK_END);
    size_t bytes = ftell(file);
    fseek(file, 0, SEEK_SET);
    std::vector<uint32_t> data((bytes + 3) / 4);
    if(fread(data.data(), 1, bytes, file) != bytes) exit(1);
    fclose(file);
    return data;
}

int main(int argc, char **argv)
{
    if(argc < 2)
    {
        fprintf(stderr, "usage: chord_screen <data.bin> [CHORD ...]\n       chord_screen <data.bin> [--window SECONDS] --draw CHORD\n       chord_screen <data.bin> --draw WORD DETAIL\n");
        return 1;
    }
    std::vector<uint32_t> file = ReadFile(argv[1]);
    DataFile              data;
    if(!OpenData((const uint8_t *)file.data(), &data))
    {
        fprintf(stderr, "%s is not a model file\n", argv[1]);
        return 1;
    }
    ChordTable table = LoadChords(data.chords);
    int        first = 2, window = 5;
    if(argc > first + 1 && strcmp(argv[first], "--window") == 0)
    {
        window = atoi(argv[first + 1]);
        first += 2;
    }

    // One picture, drawn as the board draws it (ShowChord and ShowState in firmware/chordformer/chordformer.cpp)
    if(argc > first + 1 && strcmp(argv[first], "--draw") == 0)
    {
        Screen screen;
        char   top[kScreenText], name[kScreenText], windows[kScreenText];
        WriteModelName(data.model_bytes, data.step, top);
        if(argc > first + 2)
            DrawScreen(screen, top, argv[first + 1], Font_11x18, argv[first + 2]);
        else
        {
            WriteChordName(argv[first + 1], name);
            WriteWindow(window, windows);
            DrawScreen(screen, top, name, strcmp(argv[first + 1], "N") == 0 ? Font_11x18 : Font_16x26, windows);
        }
        for(size_t y = 0; y < kScreenHigh; y++)
        {
            for(size_t x = 0; x < kScreenWide; x++) putchar(screen.pixels[(y / 8) * kScreenWide + x] >> (y % 8) & 1 ? '#' : '.');
            putchar('\n');
        }
        return 0;
    }

    // The table, or the chords named
    for(size_t i = 0; i < table.count; i++)
    {
        const char *label = table.chords[i].name;
        bool        asked = argc == first;
        for(int a = first; a < argc; a++) asked = asked || strcmp(argv[a], label) == 0;
        if(!asked) continue;
        char written[kScreenText];
        WriteChordName(label, written);
        printf("screen %s %s\n", label, written);
    }
    return 0;
}
