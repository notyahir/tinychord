# Setting up

Everything here was done on one Mac. Nobody has tried it on another computer.

## To open the app

Run `./chords --setup` once ([`tools/setup.sh`](../tools/setup.sh)). It does steps 1 and 2 below, without `torch`, then makes a test chord and has the model name it on your computer. On a Mac with Homebrew it installs Python 3.11 and ffmpeg if they are missing and asks macOS for the compiler. Anywhere else it says what is missing and stops. The same by hand:

1. Make a Python 3.11 environment in the repository and install the packages:

   ```
   python3.11 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

   The app does not need `torch` (the last package, and the largest), so you can delete its line for that. `./chords` uses `.venv` when it is there. `TINYCHORD_PYTHON` names another Python to use. With neither, `./chords` looks for a folder next to this repository that only its authors have, and then for `python3`.
2. Install **ffmpeg** (for a laptop's sound input) and a **C++ compiler**. On a Mac, `xcode-select --install` gives the compiler. Each time the app runs it compiles the board's code for the laptop, about a second on ours.
3. Four **model files** come with the repository: TinyChord-6.4MB, which `./chords` uses unless `--model` names another, TinyChord-0.68MB, TinyChord-0.17MB and the model the 256 KB program is made for. Each is a `data.bin` in its own folder of `models/`, for example `models/distilled_every4/data.bin`. [`models/README.md`](../models/README.md) lists all seven and how to make the other three. One of the three is ChordFormer as released. Its weights came without permission to pass them on, so we cannot post it.
4. Run `./chords`. With `--terminal` in front of any of its arguments it prints in the terminal and opens no page: `./chords --terminal song.wav`, `./chords --terminal --live`.

## To flash the board

You need a Daisy Pod, `arm-none-eabi-gcc`, `dfu-util`, and libDaisy, built. The makefiles look for libDaisy in `~/Desktop/DaisyExamples/libDaisy`. Set `LIBDAISY_DIR` if yours is somewhere else. A new board needs the Daisy bootloader once: `tools/flash.sh bootloader`. When `flash.sh` asks, use the board's BOOT and RESET buttons.

```
DATA=$PWD/models/distilled_every4/data.bin tools/flash.sh chordformer 30
```

This builds the program, sends it and the model to the board, and shows 30 seconds of what the board prints. It has worked when it prints `ready for clips`.

- **Always name a model with `DATA=`.** Without it, `flash.sh chordformer` sends the released model, and `flash.sh chordformer_256k` the small model that program is made for.
- A 6.4 MB model takes 10 to 15 minutes to send. **Do not unplug the board while it is sending.** A cut transfer leaves the board without a model. Run the same command again to send it again.
- Use `tools/flash.sh` or the app. Do not call `dfu-util` yourself. It gives up when the board takes more than 5 seconds to erase part of its flash, and ours often does. `tools/board/dfu_send.py` waits, and is what `flash.sh` uses. It runs `/usr/bin/python3` under `arch -x86_64` and loads the libusb that `dfu-util` uses from the path in its `LIBUSB` line, which is for Intel Homebrew. On an Apple chip that needs Rosetta and an Intel Homebrew libusb.

## To use the tools

Run them from the top of the repository with the Python from step 1, here `$PY`. [tools/README.md](../tools/README.md) says what each one does, and the comment at the top of each file lists its options. `-I` makes Python ignore `PYTHON*` variables and packages installed for your user.

| To | Run | Needs the board |
|---|---|---|
| Record 20 s from the board's line input and print the chords | `$PY -I tools/board/listen.py --seconds 20` | yes |
| Run the same clips on the board and the laptop and compare | `$PY -I tools/board/board_check.py ireal_held --clips 4 --clip-seconds 80 --pool 4 --features board --attention 16 --model distilled_every4` | yes |
| Score a dataset on the laptop | `$PY -I tools/score/evaluate.py ireal_held --versions --models distilled_every4 --clip-seconds 80 --pool 4 --features board --attention 16 --decode clip` | no |

The options in the last line are the setting the board uses: 80 s clips, a pool of 4 (one attention key per 4 frames read, 0.37 s of sound), the board's own front end, 16-bit attention, and decoding clip by clip. A results file is named after them.

The second and third need the two folders below. `evaluate.py` writes over the results file of its setting, and a run with different models or fewer recordings will replace the one in this repository. Work in a copy.

JSIR is our test set. Do not tune on it.

## To score JSIR or iReal, or to make models

TinyChord reads two more folders, and never writes to them. [`tools/paths.py`](../tools/paths.py) says where it looks.

- `TINYCHORD_THESIS`: the repository of the jazz chord recognition thesis this project builds on. It has the scorer and the audio and labels of JSIR and iReal.
- `TINYCHORD_RELEASED`: ChordFormer as released, with its five released copies and its source. `TINYCHORD_TEST_CLIP` is one short sound file, the test clip that goes into every model file.

GuitarSet (2.1 GB, from [Zenodo](https://zenodo.org/records/3371780)) goes in `data/guitarset/`, with its `annotation` and `audio_mono-pickup_mix` folders. Run `tools/score/guitarset_labels.py` first.
