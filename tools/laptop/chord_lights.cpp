// Prints what the Daisy Pod's two lights show for the chords of a model's table, from the board's own
// code (firmware/common/chord_lights.h). Each line is the "lights" line the board prints for that chord,
// so the two can be compared word for word. With no chord named, every chord of the table is printed.
//
//   c++ -std=c++14 -O2 -o /tmp/chord_lights tools/laptop/chord_lights.cpp
//   /tmp/chord_lights models/distilled_every4/data.bin [CHORD ...]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../../firmware/common/chord_lights.h"
#include "../../firmware/common/data_file.h"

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
        fprintf(stderr, "usage: chord_lights <data.bin> [CHORD ...]\n");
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
    for(size_t i = 0; i < table.count; i++)
    {
        const Chord &chord  = table.chords[i];
        bool         wanted = argc == 2;
        for(int a = 2; a < argc; a++) wanted = wanted || strcmp(argv[a], chord.name) == 0;
        if(!wanted) continue;
        const ChordLights lights = LightsOf(chord);
        printf("lights %s root %d %d %d triad %d %d %d seventh %d\n", chord.name, lights.root.red, lights.root.green, lights.root.blue,
               lights.triad.red, lights.triad.green, lights.triad.blue, lights.seventh);
    }
    return 0;
}
