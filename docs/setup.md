# Setting up

Everything here has been run on one Mac with an Apple chip, and nowhere else. The app's sound inputs, the flashing script and the board's serial port are written for macOS.

What you want decides what you need:

| To | You need |
|---|---|
| Open the app and name the chords of a sound file or of the laptop's sound input | This repository, Python 3.11, ffmpeg and a C++ compiler. No board |
| Reproduce the results: run every model in git on a test sound, and work out the README's tables of scores again | The same. One command, `./reproduce` |
| Run it on a Daisy Pod | The above, a Daisy Pod, and the tools to build and flash its programs |
| Score a dataset, or make a model | The above, and two folders that do not come with this repository and are not public |

## To open the app

Run `./chords --setup` once ([`tools/setup.sh`](../tools/setup.sh)). It does steps 1 and 2 below, without `torch`, then makes a test chord and has the model name it on your computer. On a Mac with Homebrew it installs Python 3.11 and ffmpeg if they are missing and asks macOS for the compiler. Anywhere else it says what is missing and stops. The same by hand:

1. Make a Python 3.11 environment in the repository and install the packages:

   ```
   python3.11 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

   The app does not need `torch` (the last package, and the largest), so you can delete its line for that. `./chords` uses `.venv` when it is there. `TINYCHORD_PYTHON` names another Python to use.
2. Install **ffmpeg** and a **C++ compiler**. The app needs both to start: ffmpeg lists and reads the laptop's sound inputs, and each time the app runs it compiles the board's code for the laptop, which takes about a second. On a Mac, `xcode-select --install` gives the compiler.
3. Five **model files** come with the repository: TinyChord-6.4MB, which `./chords` uses unless `--model` names another, TinyChord-0.68MB, TinyChord-0.17MB, the model of TinyChord-256KB-5s, and the streaming model. Each is a `data.bin` in its own folder of `models/`, for example `models/distilled_every4/data.bin`. [`models/README.md`](../models/README.md) lists every model and how the others are made. One of the others is ChordFormer as released. Its weights came without permission to pass them on, so we cannot post it.
4. Run `./chords`.

```
./chords                     open the app in a browser
./chords song.wav            open it with the chords of a sound file
./chords song.wav --model distilled_rank32_mrank32_every4_4bit_packed_half
                             the same with another model: options go after the file
./chords --mic               open it listening to the laptop's sound input
./chords --stream            the laptop's live sessions use the streaming model
./chords --terminal song.wav print the chords in the terminal
```

The terminal tools also write or open a small page of their own; `--no-open` stops that. `--reference chords.lab` scores a file against the right chords, which needs the scorer of the thesis repository (the last section). Without it the chords are named and not scored.

## To flash the board

You need:

- A **Daisy Pod**: Electro-Smith's board with a Daisy Seed on it. The USB cable goes into the socket on the Daisy Seed itself. The Pod's own USB socket is not used.
- The **Arm compiler**, `arm-none-eabi-gcc`, and **`dfu-util`**. We used GNU Arm Embedded Toolchain 10.3-2021.10 and dfu-util 0.11. Ours came with Electro-Smith's [Daisy toolchain](https://github.com/daisyaudio/DaisyToolchain) for macOS, version 0.2.0, which installs in `/Library/DaisyToolchain` and links its programs into `/usr/local`.
- **libDaisy**, built. It is a part of [DaisyExamples](https://github.com/electro-smith/DaisyExamples): clone that with its submodules and run `make` in its `libDaisy` folder. We used libDaisy at commit `85172e2` (8 January 2024). The makefiles look for it in `~/Desktop/DaisyExamples/libDaisy`. Set `LIBDAISY_DIR` if yours is somewhere else.
- The **libusb** that `dfu-util` is linked to, at `/usr/local/opt/libusb`. The Daisy toolchain puts it there. `tools/board/dfu_send.py`, which writes the board's flash, loads that library. With another libusb, change the `LIBUSB` line of that file and the line under it.
- On a Mac with an Apple chip: **Rosetta** (`softwareupdate --install-rosetta`). The toolchain's programs and its libusb are Intel ones, so `dfu_send.py` runs `/usr/bin/python3` as an Intel program to load the library.

A new board needs the Daisy bootloader once: `tools/flash.sh bootloader`. When `flash.sh` asks, use the board's BOOT and RESET buttons. Then:

```
DATA=$PWD/models/distilled_every4/data.bin tools/flash.sh chordformer 30
```

This builds the main program, sends the model and the program to the board, and shows 30 seconds of what the board prints. It has worked when it prints `ready for clips`. Close the terminal that is listening before you open the app: only one program can use the board's port. Five seconds after the listening ends, the board starts naming live chords by itself, as it does whenever no program on the laptop has its port open. The app and the tools end that when they open the port.

- **Name the model with `DATA=`, with its full path.** Without it, `flash.sh chordformer` sends TinyChord-6.4MB, and `flash.sh chordformer_256k` the model that program is made for.
- TinyChord-6.4MB takes 10 to 15 minutes to send. **Do not unplug the board while it is sending.** A cut transfer leaves the board without a model. Run the same command again to send it again.
- A model is sent only if it is not the last one sent. The record of that is the file `firmware/chordformer/build/data.flashed`, in the repository and not on the board. **Before the first send to a second board, delete that file**, or the board gets the program and no model.
- Use `tools/flash.sh` or the app. Do not call `dfu-util` yourself. It gives up when the board takes more than 5 seconds to erase part of its flash, and ours often does. `dfu_send.py` waits.
- In the app, choosing a model on Tools with a Daisy Pod plugged in runs the same script: it builds the main program from `firmware/` and flashes it with the model.

The other two programs:

```
tools/flash.sh chordformer_256k 30      the 256 KB program, with its model
tools/flash.sh stream_live 8            the streaming program
```

The streaming program keeps its model in memory, not in flash. The app sends it whenever the board has none, and Tools, "Choose the Daisy Pod's Program", switches between the main program and the streaming one. [`firmware/stream_live/`](../firmware/stream_live/) has the rest.

## To use the tools

Run them from the top of the repository with the Python from step 1, here `$PY` (`.venv/bin/python`). [tools/README.md](../tools/README.md) says what each one does, and the comment at the top of each file lists its options. `-I` makes Python ignore `PYTHON*` variables and packages installed for your user.

| To | Run | Needs |
|---|---|---|
| Run every model in git on a test sound, and work out the README's tables of scores again | `./reproduce` | the clone |
| See what a model file holds | `$PY -I tools/make_models/model_bytes.py distilled_every4` | the clone |
| Compare two models on a results file | `$PY -I tools/score/compare.py ireal_held clips_80s_pool_4_features_board_attention_16_decode_clip board_distilled_every4 board_distilled_rank32_mrank32_every4_4bit_packed_half` | the clone |
| Record 20 s from the board's line input and print the chords | `$PY -I tools/board/listen.py --seconds 20` | the board |
| Check a streaming board against the laptop | `$PY -I tools/board/stream_check.py song.wav` | the board, running the streaming program |
| Run the same clips on the board and the laptop and compare | `$PY -I tools/board/board_check.py ireal_held --clips 4 --clip-seconds 80 --pool 4 --features board --attention 16 --model distilled_every4` | the board and the two folders |
| Score a dataset on the laptop | `$PY -I tools/score/evaluate.py ireal_held --versions --models distilled_every4 --clip-seconds 80 --pool 4 --features board --attention 16 --decode clip` | the two folders and `torch` |

The options in the last two lines are the setting the board uses: 80 s clips, a pool of 4 (one attention key per 4 frames read, 0.37 s of sound), the board's own front end, 16-bit attention, and decoding clip by clip. A results file is named after them.

`evaluate.py` writes over the results file of its setting, with the versions whose predictions are on your disk. Predictions are not in git, so a run in a clone replaces the file in this repository with a shorter one. Work in a copy, or put the file back with `git checkout`.

JSIR is our test set. Do not tune on it.

### What each tool needs

| Needs | Tools |
|---|---|
| The clone | The app and the terminal tools on a file or the laptop's sound input, `./reproduce`, `compare.py`, `model_bytes.py`, `export_frontend.py`, and the laptop programs of `tools/laptop/` by hand (`chord_screen.cpp` also needs libDaisy's fonts) |
| A download | `guitarset_labels.py` (GuitarSet), `tools/app/look.py` (the `playwright` package and Google Chrome) |
| The board | `flash.sh`, `dfu_send.py`, `listen.py`, `layer_bench.py`, `stream_check.py`, `./chords --live` |
| The board and the two folders | `board_check.py`, `cable_check.py` |
| The two folders and `torch` | `evaluate.py`, `export_model.py`, `prune.py`, `distill.py`, `reexport.py` |
| Files that are not in git | `frontier.py`: the results and the model file of every model timed on the board |

## To score a dataset, or to make models

TinyChord reads two more folders, and never writes to them. Neither comes with this repository, and neither is available publicly. So a clone alone cannot score a dataset or make a model. It can run the app, flash the board, work out the README's tables of scores again (`./reproduce`), and compare models on the results files in git. [`tools/paths.py`](../tools/paths.py) looks for each beside the repository unless its variable names another place.

- `TINYCHORD_THESIS`: the repository of the jazz chord recognition thesis this project builds on. From it the tools read `scorer.py`, the chord labels in `labels/<dataset>/`, and the audio: `data/iRealPro`, `data/JSIR/audio`, `data/osu2017/music` and `renders/ireal_midi`.
- `TINYCHORD_RELEASED`: ChordFormer as its authors released it. The tools read its five released copies in `checkpoints/chordformer/*.sdict` and its source in `runtime_src/chordformer/`.
- `TINYCHORD_TEST_CLIP`: one short sound file, the test clip that goes into every model file.

GuitarSet (2.1 GB, from [Zenodo](https://zenodo.org/records/3371780)) goes in `data/guitarset/` of this repository, with its `annotation` and `audio_mono-pickup_mix` folders. Run `tools/score/guitarset_labels.py` first.
