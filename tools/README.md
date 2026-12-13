# Tools

Everything here runs on the laptop. Each folder is one task. Run a tool from the top of the repository, for example `$PY -I tools/make_models/model_bytes.py distilled_every4`, where `$PY` is a Python 3.11 with the packages of `requirements.txt` (`.venv/bin/python` after `./chords --setup`). The comment at the top of each file lists its options. [`docs/setup.md`](../docs/setup.md#what-each-tool-needs) says which tools run from a clone alone, which need the board, and which need the two outside folders.

| File | What it does |
|---|---|
| `flash.sh` | Builds a program, sends it and a model to the board, and shows what the board prints |
| `setup.sh` | `./chords --setup`: makes `.venv` with the packages the app needs, checks the compiler and ffmpeg, and has the model name a test chord |
| `reproduce.py` | `./reproduce`: has every model in git name the chords of a test sound on the laptop, and works out the README's tables of scores again from the results files in `eval/results/` |
| `paths.py` | Where this machine keeps what the repository reads but does not hold: the thesis repository (the scorer, JSIR and iReal), ChordFormer as released, and the test clip that goes into every model file |

## `make_models/`: make a model file

| File | What it does |
|---|---|
| `export_model.py` | Writes a model as the file the board reads. On its own it writes ChordFormer as released |
| `prune.py` | Removes parts of the network and refits the rest, makes matrices low-rank, and adapts the filters to a model that reads every N-th frame |
| `distill.py` | Trains a model to give the average answer of the five released copies (distillation) |
| `reexport.py` | Writes a trained model again with fewer bits per weight |
| `export_frontend.py` | Writes the front end's tables, from librosa |
| `model_bytes.py` | Lists how many bytes each part of a model file uses |

## `board/`: talk to the board over USB

| File | What it does |
|---|---|
| `board_check.py` | Runs the same clips on the board and on the laptop, and compares the chords, the numbers, the time and the memory |
| `cable_check.py` | Plays clips into the board's audio input, and compares what it heard |
| `listen.py` | Asks the board to record and prints the chords |
| `stream_check.py` | Sends a sound file to a board that runs the streaming program, and compares its chords and scores with the laptop's |
| `layer_bench.py`, `layer_bench.cpp` | Times one layer with its weights in different memories |
| `dfu_send.py` | Writes a file to the board's flash. `flash.sh` uses it |

## `laptop/`: the board's code on the laptop

These are small programs around `firmware/common/`. The Python tools compile the first two when they need them.

| File | What it does |
|---|---|
| `run_clips.cpp` | Runs the network and the decoder |
| `audio_features.cpp` | Runs the front end |
| `tiny_check.cpp` | Checks the 256 KB program's network and decoder against the main program's |
| `chord_lights.cpp` | Prints the colours the board's two lights show for each chord |
| `chord_screen.cpp` | Prints how the board's screen writes each chord, and draws its pictures. Needs libDaisy's fonts |
| `stream_laptop.cpp` | The streaming program's chain, one sample at a time. The app builds it for `./chords --stream` |

## `score/`: measure accuracy

| File | What it does |
|---|---|
| `evaluate.py` | Scores a dataset |
| `compare.py` | Compares two models recording by recording, with standard errors |
| `frontier.py` | Lists size, time and accuracy for the models timed on the board. It needs every one of those models' files and results, which a clone does not have: `eval/results/frontier.csv` is what it wrote |
| `guitarset_labels.py` | Writes GuitarSet's chords in the format the scorer reads |

## `app/`: use it

| File | What it does |
|---|---|
| `server.py` | The small web server behind `./chords` |
| `page/` | The pages it serves. [README](app/README.md) |
| `chords_of.py` | Names the chords of a sound file, in the terminal |
| `chords_live.py` | Names chords live, in the terminal |
| `look.py` | Takes a picture of every state of the text screen, and of the mouse page with `--mouse`, with no board and no sound. For work on the pages |
