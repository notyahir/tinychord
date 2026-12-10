// The streaming model, live on the laptop: 16-bit samples at 22,050 a second arrive on standard input (from ffmpeg)
// and go one at a time through the live chain the streaming program runs on the board (firmware/stream_live): the
// live front end (live_frontend.h), the streaming network (stream_net.h) and the live decoder. tools/app/server.py
// builds it on first use and runs it for the laptop's streaming source, and tools/board/stream_check.py compares
// the board with it. From the top of the repository:
//   c++ -std=c++14 -O2 -ffp-contract=off -I firmware/common -o stream_laptop tools/laptop/stream_laptop.cpp
//   ffmpeg -i song.wav -ac 1 -ar 22050 -f s16le - | ./stream_laptop models/stream_0.17_8bit/data.bin 54 15 60
// The arguments are DATA KEYS SWITCH_COST MINUTES: a streaming model's data.bin, the past frames attention keeps,
// what the decoder charges for a change of chord (54 and 15 are what the board's program is built with), and the
// longest session it has room for. It prints what the board prints, so one reader serves both:
//   "chord <s> <name>"   each time the chord shown changes, <s> the time of the step in seconds of audio
//   "live <s> s: <n> steps, loudest <x>, waiting 0 of 0, lost 0"   once a second of audio, <x> of full scale
//   "step: mean <us> us, longest <us> us"   with each live line here (the board gives it only at the end), on this laptop
// and at the end of the input, or once MINUTES of audio have filled the front end's rows (44.7 MB an hour):
//   "stream <n> steps, fingerprint <hex>", "step: mean ...", "live stopped after <n> steps, 0 samples lost",
//   "clip done". The fingerprint covers every step's scores, as the board's does, so a file sent to the board with
//   "tinychord:audio" must give the same one, and the same chord lines, character for character: numbers are
//   printed as the board prints them (PrintAsBoard).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define STREAM_KEYS_MOST 64 // as firmware/stream_live builds it; only the room for attention weights depends on it
#include "data_file.h"
#include "live_frontend.h"
#include "stream_net.h"

static std::vector<uint8_t> ReadFile(const char *path)
{
    std::vector<uint8_t> bytes;
    FILE                *f = fopen(path, "rb");
    if(!f) return bytes;
    fseek(f, 0, SEEK_END);
    bytes.resize(ftell(f));
    fseek(f, 0, SEEK_SET);
    if(fread(bytes.data(), 1, bytes.size(), f) != bytes.size()) bytes.clear();
    fclose(f);
    return bytes;
}

static uint32_t Fnv(const void *bytes, size_t n, uint32_t h)
{
    const uint8_t *p = (const uint8_t *)bytes;
    for(size_t i = 0; i < n; i++) h = (h ^ p[i]) * 16777619u;
    return h;
}

// A number as the board prints it (libDaisy's FLT_FMT and FLT_VAR): a space where a minus sign would go, then the
// digits cut, not rounded. A time of 5.4335 s is "5.433" on the board, where "%.3f" would give "5.434" for some.
static void PrintAsBoard(float x, int digits)
{
    const float size = fabsf(x);
    printf("%c%d.%0*d", x < 0 ? '-' : ' ', (int)size, digits, (int)((size - (int)size) * pow(10, digits)));
}

int main(int argc, char **argv)
{
    if(argc < 5)
    {
        fprintf(stderr, "usage: stream_laptop DATA KEYS SWITCH_COST MINUTES < 16-bit samples\n");
        return 2;
    }
    size_t keys    = (size_t)atoi(argv[2]);
    float  cost    = (float)atof(argv[3]);
    double minutes = atof(argv[4]);
    std::vector<uint8_t> data = ReadFile(argv[1]);
    DataFile             file;
    static float         arena[1 << 20];
    Model                model;
    if(data.empty() || !OpenData(data.data(), &file) || !LoadModel(file.model, &model, arena, sizeof(arena) / sizeof(float)) || keys == 0 || keys > kStreamKeysMost
       || minutes <= 0)
    {
        fprintf(stderr, "cannot load %s as a streaming model with %zu keys\n", argv[1], keys);
        return 1;
    }
    ChordTable table = LoadChords(file.chords);

    // The rows hold every frame read of the session, so their number sets how long it can run
    const size_t       room = (size_t)(minutes * 60 * kAudioRate / (kLiveStep * kHop)) + 2;
    std::vector<float> rows(room * kCqtBins), memory(StreamFloats(model, keys));
    static LiveFrontend lf;
    StartLive(lf, rows.data(), room);
    Stream s;
    StartStream(&s, model, keys, memory.data());
    LiveDecoder d;
    StartDecoder(d);

    float    features[kBins], scores[kScores];
    uint32_t print = 2166136261u;
    size_t   steps = 0, shown = kMaxChords, taken = 0;
    double   total_us = 0.0, longest_us = 0.0;
    int      loudest = 0;
    int16_t  piece[512]; // 23 ms of sound: what one read waits for at most
    bool     full = false;
    size_t   got;
    while(!full && (got = fread(piece, sizeof(int16_t), sizeof(piece) / sizeof(int16_t), stdin)) > 0)
        for(size_t i = 0; i < got; i++)
        {
            loudest = abs((int)piece[i]) > loudest ? abs((int)piece[i]) : loudest;
            taken++;
            if(PushLive(lf, piece[i], features))
            {
                // A step, timed as the board times it: the network and the decoder, not the front end
                const auto began = std::chrono::steady_clock::now();
                StepStream(&s, features, scores);
                print            = Fnv(scores, sizeof(scores), print);
                const size_t now = StepDecoder(d, table, scores, cost);
                const double us  = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - began).count();
                total_us += us;
                longest_us = us > longest_us ? us : longest_us;
                steps++;
                if(now != shown)
                {
                    shown = now;
                    printf("chord ");
                    PrintAsBoard((float)taken / kAudioRate, 3);
                    printf(" %s\n", table.chords[now].name);
                    fflush(stdout);
                }
            }
            else if(lf.next >= lf.room)
            {
                full = true; // the rows are full: the board stops here too
                break;
            }
            if(taken % kAudioRate == 0)
            {
                printf("live ");
                PrintAsBoard((float)taken / kAudioRate, 3);
                printf(" s: %zu steps, loudest ", steps);
                PrintAsBoard(loudest / 32768.0f, 4);
                printf(", waiting 0 of 0, lost 0\n");
                printf("step: mean %d us, longest %d us\n", (int)(steps ? total_us / steps : 0), (int)longest_us);
                fflush(stdout);
                loudest = 0;
            }
        }
    printf("stream %zu steps, fingerprint %08x\n", steps, (unsigned)print);
    printf("step: mean %d us, longest %d us\n", (int)(steps ? total_us / steps : 0), (int)longest_us);
    if(full) printf("live stopped: the front end's rows are full after %g minutes\n", minutes);
    printf("live stopped after %zu steps, 0 samples lost\n", steps);
    printf("clip done\n");
    fflush(stdout);
    return 0;
}
