# tools/laptop

The board's own code, built to run on a laptop. These programs read files, cut recordings into clips, call the headers of `firmware/common/`, and write the answer. A laptop score therefore stands for the board.

| File | What it does | Compiled by |
|---|---|---|
| `run_clips.cpp` | The network and the decoder, over a whole recording, clip by clip | `score/evaluate.py`, `board/board_check.py`, `board/cable_check.py`, the app |
| `audio_features.cpp` | The front end | the same |
| `tiny_check.cpp` | The 256 KB program's network and decoder against the main program's | you, by hand |
| `chord_lights.cpp` | The lights' colours for each chord | you, by hand |
| `chord_screen.cpp` | How the screen writes each chord, and its pictures | you, by hand, with libDaisy |

The Python tools build the first two when they need them:

```
c++ -std=c++14 -O2 -ffp-contract=off -o run_clips tools/laptop/run_clips.cpp
```

`-ffp-contract=off` is the important part. Without it the compiler may merge a multiply and an add, and the laptop would get different numbers from the board.

## `run_clips`

```
run_clips data.bin features.bin frames-per-clip output.lab [margin] [pool] [attention] [shifts] [tuning] [decode] [log-probs]
```

```
for each clip of the recording:
    run the network on its frames
decode (once over the whole recording, or clip by clip)
write the chords with their start and end times
print the time the network and the decoder took, and the fingerprints
```

The arguments in brackets are by position: to give one, give those before it.

| Argument | Default | What it does |
|---|---|---|
| margin | 0 | Frames the network also sees before and after each clip. Only for models that read every frame |
| pool | 1 | How many frames read share one attention *key* (what each frame read is compared with). The board uses 4 |
| attention | `float` | `16`: attention's products on 16-bit whole numbers |
| shifts | 1 | How many runs of the network to average, on the spectrogram slid by 0, -1, +1, ... semitones |
| tuning | 0 | `1`: the input starts a bin higher or lower, to follow the clip's tuning. The tuning found is printed last |
| decode | `recording` | `clip`: each clip is decoded by itself, as the board does |
| log-probs | none | A file for the *log-probabilities* the decoder reads: the logarithm of the probability of each class, 100 floats for each frame read |

A *fingerprint* is a 32-bit number worked out from a block of bytes, used to check that two machines have the same numbers. The four fingerprints after the network's blocks are those of the last clip (and of its last run). The scores, log-probabilities and chords are those of the whole recording.

## `audio_features`

```
audio_features sound.raw frames-per-clip features.out [codec] [N] [compact] [exact]
```

Takes 16-bit samples at 22,050 Hz and writes 288 floats for each frame. The words after the third can be in any order:

- `codec`: the sound is at 48,000 Hz and goes through the board's resampler first.
- a number `N`: only every N-th frame of each clip is computed, and the others read as silence.
- `compact`: the frames that are not computed are left out of the file.
- `exact`: every frame is computed, so that the loudest value is the usual one, and only every N-th is stored.

## Checking

```
c++ -std=c++14 -O2 -ffp-contract=off -o tiny_check tools/laptop/tiny_check.cpp
./tiny_check data.bin features.bin frames-per-clip [pool] [arena floats]
```

runs the main program's and the 256 KB program's network and decoder on every clip of a features file (the pool is 4 unless given). It prints how many clips agree in every fingerprint, on how many frames the chords agree, and the most of the *arena* any clip used (the arena is the block of scratch memory the 256 KB program shares among its stages). For up to three clips that differ it prints their fingerprints.

```
c++ -std=c++14 -O2 -o chord_lights tools/laptop/chord_lights.cpp
./chord_lights data.bin [CHORD ...]
```

prints one line for each chord named, or for every chord of the model.

```
c++ -std=c++14 -O2 -I $LIBDAISY/src -o chord_screen -x c++ tools/laptop/chord_screen.cpp $LIBDAISY/src/util/oled_fonts.c
./chord_screen data.bin [CHORD ...]
./chord_screen data.bin --draw C:maj7
./chord_screen data.bin --draw Ready ""
```

prints how the board's screen writes each chord named, or every chord of the model. With `--draw` it prints one picture of the screen, 64 rows of 128 characters with `#` for a lit pixel: a chord as it stands while live chords run, or a word and the detail under it. `LIBDAISY` is where libDaisy is; the fonts are its own.
