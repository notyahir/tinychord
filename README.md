# TinyChord

ChordFormer, a transformer that names the chords in jazz recordings, on a Daisy Pod (an STM32H750 microcontroller at 480 MHz). The board records the sound, computes the network's input, runs the network and decodes the chords, faster than real time. Final project for MIT 6.5940 (TinyML and Efficient AI Computing), fall 2026.

This page says how to run it and where things are. How it works is in [guide/how_tinychord_works.pdf](guide/how_tinychord_works.pdf).

## Result

| | Model as released | TinyChord |
|---|---|---|
| Board time for 1 s of audio | 2.10 s for the network only, its input computed on a laptop | 0.37 s from sound to chord names, all computed on the board |
| JSIR accuracy, `maj_or_min` / `true_sevenths` | 45.3 / 32.4 | 48.4 / 36.9 |
| Network weights | 24.5 MB of floats (6.38 MB as 8-bit integers, which is what the 2.10 s ran) | 6.38 MB on the board; 0.68 MB and 0.17 MB in the smaller models |
| Peak memory, 80 s clip | not measured | 17.6 MB of external RAM |

- JSIR is the jazz test set: 210 recordings, 20 hours. `maj_or_min` asks for the right root and third, `true_sevenths` also for the fifth and seventh. Both are the thesis repo's scorer.
- Times are measured on the board. Accuracy is computed on the laptop, running the board's C++ code. The two give the same answers: the board ran all of JSIR once and named the laptop's chord on every one of 3,161,998 frames.
- The smaller models trade accuracy for size: the 0.68 MB one scores 47.0 / 36.1 and the 0.17 MB one 40.7 / 28.0, which is below the model as released.
- Sizes are the network's weights. A model file is about 0.17 MB larger (0.63 MB for `full`): it also holds the decoder's chord table and a test clip the board checks itself with.
- The 0.17 MB model, stored with 32-bit floats (0.23 MB), also runs 5 s clips in 254 KB of the chip's own RAM (`firmware/chordformer_256k`, measured on the board). The clip's audio is held outside those 254 KB.
- The files behind these numbers are in `eval/results/`.

## Run it

[Setting up another machine](#setting-up-another-machine) lists what these need.

| To | Run | Needs the board |
|---|---|---|
| Open the app | `./chords` | no, but uses it if plugged in |
| Build the firmware and flash it with a model | `DATA=$PWD/models/distilled_every4/data.bin tools/flash.sh chordformer 30` | yes |
| Record 20 s from the board's input and print the chords | `$PY -I tools/listen.py --seconds 20` | yes |
| Run the same clips on the board and the laptop and compare | `$PY -I tools/board_check.py ireal_held --clips 4 --clip-seconds 80 --pool 4 --features board --attention 16 --model distilled_every4` | yes |
| Score a dataset on the laptop with the board's code | `$PY -I tools/evaluate.py ireal_held --versions --models distilled_every4 --clip-seconds 80 --pool 4 --features board --attention 16` | no |

- `$PY` is a Python 3.11 with the packages of `requirements.txt`. `-I` runs it isolated from the user's own Python settings. `./chords` finds its Python by itself: `$TINYCHORD_PYTHON` if set, else `python3`.
- The `30` after `chordformer` is how many seconds of the board's output to show after flashing.
- `--clip-seconds 80 --pool 4 --features board --attention 16` is the setting the board runs: 80 s clips, one attention key for every 4 frames the model reads, the board's own front end, 16-bit attention.
- `tools/evaluate.py jsir` reads the test set. Read [Rules](#rules) first.

Flashing:

- Always name the model with `DATA=`. Without it, `flash.sh chordformer` sends `models/full`, and `flash.sh chordformer_256k` the small model that build is sized for.
- A 6.4 MB model takes 10 to 15 minutes to send and a small one about 2.5 (laptop clock, 27 November 2026). Do not unplug the board meanwhile: a send cut short leaves it without a model.
- Flash with `tools/flash.sh` or the app, not with `dfu-util` directly. `dfu-util` gives up when the board takes more than 5 s to erase part of its flash, which it now often does; `tools/dfu_send.py` waits, and its header has the measurements.

## The app

`./chords` opens a text screen in the browser, worked with the arrow keys, Enter, Space and Esc.

| Screen | What it does |
|---|---|
| Live | The chord sounding now, its notes on a keyboard, the last 45 s, the input's level. Space starts and stops listening |
| Recording | Files and kept sessions, each with its chords and their start times. Drop a sound file anywhere on the screen to add one |
| System | The model, the board, and what the session measured |
| Tools | Choose the model, choose the look, look for the board again, keep a session or save its chords |

Choosing a model on Tools makes it the app's model. If the board holds a different one, the app sends it there and reports the board's check of itself; leave the board plugged in and the app open until it is done.

`./chords --live`, `./chords --mic` and `./chords song.wav` open the app already at work, and `./chords --terminal` prints chords without it. [tools/app/README.md](tools/app/README.md) covers the rest: the looks, the mouse-driven page, and the files of the app.

## The Pod's lights

While the board names chords live, its two lights show the chord sounding now. Both are off for "no chord".

| Light | Shows | Colours |
|---|---|---|
| 1 | The root, round the colour wheel by fifths | C red, G orange, D yellow, A lime, E green, B spring green, F# cyan, C# azure, Ab blue, Eb violet, Bb magenta, F rose |
| 2 | The triad | major yellow, minor blue, sus4 green, sus2 cyan, diminished red, augmented magenta |
| 2, blinking | The seventh | a bright blink for a major seventh, a dark blink for a flat seventh, two dark blinks for a diminished seventh |

The mapping is one file, `firmware/common/chord_lights.h`.

## Where things are

| Path | What it holds |
|---|---|
| `firmware/common/` | The code both machines run: `frontend.h` (sound to features), `chordformer.h` (the network), `decoder.h` (scores to chord names), `int8_linear.h` (the integer matrix multiply), `chord_lights.h`, `tiny_ram.h` (the 256 KB build's memory plan) |
| `firmware/chordformer/` | The board program |
| `firmware/chordformer_256k/` | The same job in 256 KB of RAM, for 5 s clips |
| `tools/` | Make a model (`prune.py`, `distill.py`, `export_model.py`), flash it (`flash.sh`), check the board against the laptop (`board_check.py`, `cable_check.py`, `listen.py`), score (`evaluate.py`, `compare.py`), the app (`app.py`), and the board's code built for the laptop (`run_clips.cpp`, `audio_features.cpp`) |
| `tools/paths.py` | Where the thesis repository and the released ChordFormer are looked for |
| `models/NAME/data.bin` | Seven models: as released (`full`), on the board (`distilled_every4`), and five smaller ones. Not in git: they hold ChordFormer's weights, which were released without a licence to pass them on |
| `eval/results/` | The 14 results files behind the numbers here and in the guide |
| `guide/`, `figures/` | The guide (`guide.md` is its source, `build.py` makes the PDF), its figures, and the scripts that draw them |
| `data/`, `labels/` | GuitarSet and its chords. Not in git |

The guide's appendices list every folder and every tool.

## Setting up another machine

To run the app and flash the board:

1. **Python 3.11** and `pip install -r requirements.txt` (torch is needed only to make models). `ffmpeg` for the laptop's sound input, and a C++ compiler (`c++`), which builds the board's code for the laptop on first use.
2. **The model files.** They are not in git (see above). Get the seven folders of `models/` (19 MB) from the authors.
3. **The board's tools**, to flash: a Daisy Pod, the Daisy toolchain (`arm-none-eabi-gcc`, `dfu-util`) and libDaisy, built. The makefiles look for libDaisy in `~/Desktop/DaisyExamples/libDaisy`; set `LIBDAISY_DIR` if it is elsewhere. A new board needs the Daisy bootloader once: `tools/flash.sh bootloader`. `tools/dfu_send.py` loads the libusb that `dfu-util` is linked to, from the path in its `LIBUSB` line; that line is written for Intel Homebrew on macOS and must be changed elsewhere.

To score datasets and make models, two more folders, which TinyChord reads and never writes to. `tools/paths.py` looks for both beside this repository, or where these variables say:

4. **The thesis repository** (`audio_chord_recognition`, `TINYCHORD_THESIS`): the scorer, and the audio and labels of JSIR and iReal.
5. **ChordFormer as released** (`TINYCHORD_RELEASED`): its five trained models and its source. `tools/export_model.py` also reads one audio excerpt, the test clip stored in every model file, from `runs/` beside that folder (`TINYCHORD_TEST_CLIP`).

GuitarSet (2.1 GB, in `data/guitarset/`) is needed only for the GuitarSet scores.

Steps 1 and 2 were tried on the authors' laptop only, with the two folders of steps 4 and 5 hidden from the app. No second machine has run any of this.

## Rules

- JSIR is the test set. Nothing is trained on it or chosen on it, and every read of it is logged with the prediction written first.
- Choices are made on held-out iReal and on GuitarSet players 4 and 5.
- Every result is checked on the laptop and on the board.
- The thesis repository is never written to.
- New models get new names. `models/distilled_every4` is never overwritten.

## Known limits

- All code here was written and run by Claude (Claude Code), directed by Yahir Hernandez, who has not reviewed it yet.
- The board computes everything, but a laptop starts each run over USB and reads the answer. The board waits for its USB port to be opened before it starts (read from libDaisy's code); it has not been tried on power alone.
- Only line-level sound from a laptop has gone into the Pod's input, not an instrument.
- The lights' colours have not been checked by eye.
- Sending a model to the board is 3 to 4 times slower than it was on 22 November 2026. The flash chip on this Daisy Seed itself became slow: timed from the board's own program on 28 November, it takes 0.2 to 0.3 s to erase 4 KB. The laptop, the tools, the bootloader, wear, temperature and the supply voltage were each measured and ruled out. What changed in the chip is not known. What it stores reads back correctly.

## Credits and licences

| What | Whose | Terms |
|---|---|---|
| ChordFormer, the model | Akram, Dettori, Colla and Buttazzo, arXiv:2502.11840 | Its weights came without a licence to pass them on, so no model file is here |
| The chord decoder, `firmware/common/decoder.h` | A port of `extractors/xhmm_ismir.py` from Music X Lab's [ISMIR2019-Large-Vocabulary-Chord-Recognition](https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition) | MIT, in [NOTICE.txt](NOTICE.txt) |
| The front end's tables, `firmware/common/frontend_tables.h` | Computed by librosa 0.9.2 (`tools/export_frontend.py`) | ISC |
| JSIR | Lee and Jeong, arXiv:2610.15356 | Annotations CC BY-SA 4.0. Here: scores per recording, named by YouTube id |
| GuitarSet | Xi, Bittner, Pauwels, Ye and Bello, ISMIR 2018 | CC BY 4.0. Here: scores per recording |
| The text screen's typeface, inside `tools/app/font.css` | Perfect DOS VGA 437 by Zeh Fernando | Its readme states no terms |

The authors have not chosen a licence for the rest of this repository.

## Not in this repository

The experiments behind the choices (99 more models, every result, a dated log, the talk) are kept by the authors in a separate work folder.
