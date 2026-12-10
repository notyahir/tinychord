#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

// data.bin holds everything the program needs that is not code: the model, the
// decoder's chord table and a test clip. tools/make_models/export_model.py writes it.
//
// On the board it is flashed once to its own place in the QSPI flash, apart
// from the program, so that changing the code does not mean re-sending 7 MB.
//
// A file that starts with "TCD2" also says how many frames apart the frames are
// that its model reads: a model made by tools/make_models/distill.py or prune.py with --every 4 reads every
// 4th frame of the spectrogram. A "TCD1" file's model reads every frame.

struct DataFile
{
    const uint8_t *model;
    size_t         model_bytes;
    const uint8_t *chords;
    const uint8_t *clip;
    size_t         step; // the model reads every step-th frame
};

// Finds the parts of data.bin. Returns false if the bytes are not a model file,
// which on the board means it has not been flashed yet.
inline bool OpenData(const uint8_t *file, DataFile *data)
{
    bool with_step = memcmp(file, "TCD2", 4) == 0;
    if(!with_step && memcmp(file, "TCD1", 4) != 0) return false;
    const uint32_t *words = (const uint32_t *)file;
    data->model       = file + words[1];
    data->model_bytes = words[2];
    data->chords      = file + words[3];
    data->clip        = file + words[4];
    data->step        = with_step ? words[5] : 1;
    return data->step > 0;
}

// The Adler-32 checksum of a block of bytes, as zlib computes it (zlib.adler32 in
// Python). The board gives it for the model it holds, so that the laptop can tell
// two models with the same number of bytes apart (models/full and
// models/distilled_every4 have the same): tools/app/chords_of.py, board_with.
inline uint32_t Adler32(const uint8_t *bytes, size_t n)
{
    uint32_t a = 1, b = 0;
    while(n > 0)
    {
        size_t run = n < 5552 ? n : 5552; // zlib's NMAX: the most bytes whose sums still fit in 32 bits before the remainder is taken
        n -= run;
        while(run--)
        {
            a += *bytes++;
            b += a;
        }
        a %= 65521; // the largest prime below 2^16
        b %= 65521;
    }
    return (b << 16) | a;
}
