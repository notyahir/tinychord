// Runs the board's audio front end over one whole recording on the laptop. The recording is cut into
// clips, and each clip's spectrogram is computed from that clip alone, as on the board. Writes the spectrogram
// and prints how long it took. tools/score/evaluate.py and tools/board/board_check.py compile and run this.
//
//   audio_features <audio: raw 16-bit samples at 22050 Hz, 512 per frame> <frames per clip>
//                  <features out: raw floats, 288 per frame> [codec] [N] [compact] [exact]
//
// The features file holds all 288 bins of every frame. The model reads 252 of them (tools/laptop/run_clips.cpp
// picks which).
//   codec     the audio is at the codec's 48,000 samples a second and goes through the board's resampler
//             first
//   N         only every N-th frame of each clip is computed, the frames a model that reads every N-th
//             frame reads (StartClip in frontend.h). The others read as silence.
//   compact   the frames not computed are left out: the file then holds the frames computed, clip after
//             clip, one after another
//   exact     every frame is computed for the loudest value and only every N-th is stored, so those
//             frames hold the same bytes as without N
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../../firmware/common/frontend.h"

// Milliseconds on a clock that only moves forward, for timing.
double NowMs()
{
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv)
{
    bool   codec = false, compact = false, exact = false, understood = argc >= 4 && argc <= 8;
    size_t step  = 1;
    for(int i = 4; i < argc; i++)
    {
        if(strcmp(argv[i], "codec") == 0)
            codec = true;
        else if(strcmp(argv[i], "compact") == 0)
            compact = true;
        else if(strcmp(argv[i], "exact") == 0)
            exact = true;
        else if(atoi(argv[i]) > 0)
            step = atoi(argv[i]);
        else
            understood = false;
    }
    if(!understood)
    {
        fprintf(stderr, "usage: audio_features <audio> <frames per clip> <features out> [codec] [every N-th frame] [compact] [exact]\n");
        return 1;
    }

    // Step 1: read the audio
    FILE *in = fopen(argv[1], "rb");
    if(!in)
    {
        fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }
    fseek(in, 0, SEEK_END);
    size_t samples = ftell(in) / sizeof(int16_t);
    fseek(in, 0, SEEK_SET);
    std::vector<int16_t> audio(samples);
    if(fread(audio.data(), sizeof(int16_t), samples, in) != samples) return 1;
    fclose(in);
    double started = NowMs();

    // Step 2: audio from the codec is resampled first, and kept as 16-bit samples, as on the board
    if(codec)
    {
        std::vector<int16_t> resampled;
        static Resampler     resampler;
        StartResampler(resampler);
        float out;
        for(size_t i = 0; i < samples; i++)
            if(Resample(resampler, (float)audio[i] * (1.0f / 32768.0f), &out)) resampled.push_back(Sample16(out));
        audio.swap(resampled);
        samples = audio.size();
    }
    size_t frames = samples / kHop, clip_frames = atoi(argv[2]);
    if(clip_frames == 0) return 1;

    // Step 3: one clip at a time. The last clip is whatever is left. Compact, each
    // clip's frames go right after the last clip's.
    std::vector<float> features(frames * kCqtBins);
    static Frontend    frontend;
    size_t             kept = 0; // frames stored so far
    for(size_t first = 0; first < frames; first += clip_frames)
    {
        size_t n = frames - first < clip_frames ? frames - first : clip_frames;
        StartClip(frontend, features.data() + (compact ? kept : first) * kCqtBins, n, step, compact, exact);
        PushAudio(frontend, audio.data() + first * kHop, n * kHop);
        FinishClip(frontend);
        kept += compact ? FramesKept(n, step) : n;
    }
    features.resize(kept * kCqtBins);
    printf("frontend %.1f ms\n", NowMs() - started);

    // Step 4: write the spectrogram
    FILE *out = fopen(argv[3], "wb");
    if(!out || fwrite(features.data(), sizeof(float), features.size(), out) != features.size()) return 1;
    fclose(out);
    return 0;
}
