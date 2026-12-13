# models

One folder for each model, and one file in it that the board reads: `data.bin`. Five model files are in git, so that a clone runs and can flash all three programs: TinyChord-6.4MB, TinyChord-0.68MB, TinyChord-0.17MB, the model of TinyChord-256KB-5s, and the streaming model, TinyChord-0.38MB-stream. The others are made with `tools/make_models/`, which needs ChordFormer's released weights. `full` is ChordFormer's own weights. They came without permission to pass them on, so that file is not in git.

| Folder | Name in the README | Weights | Whole file | In git |
|---|---|---|---|---|
| `distilled_every4` | TinyChord-6.4MB | 6.38 MB | 6.54 MB | yes |
| `distilled_rank32_mrank32_every4_4bit_packed_half` | TinyChord-0.68MB | 0.68 MB | 0.84 MB | yes |
| `distilled_prune_75_conv25_heads50_rank32_mrank32_every4_4bit_packed_half` | TinyChord-0.39MB | 0.39 MB | 0.55 MB | no |
| `distilled_prune_93.75_conv75_heads75_rank32_mrank32_every4_4bit_packed_half` | TinyChord-0.25MB | 0.25 MB | 0.41 MB | no |
| `distilled_prune_93.75_conv75_heads75_rank24_mrank24_every4_3bit_cut9_packed_half` | TinyChord-0.17MB | 0.17 MB | 0.34 MB | yes |
| `distilled_prune_93.75_conv75_heads75_rank24_mrank24_every4_3bit_cut9_packed` | the model of TinyChord-256KB-5s, floats in 32 bits | 0.23 MB | 0.39 MB | yes |
| `stream_0.17_8bit` | TinyChord-0.38MB-stream, the streaming model | 0.38 MB | 0.55 MB | yes |
| `full` | ChordFormer as released (the first released copy), 8-bit weights | 6.38 MB | 7.00 MB | no |

A whole file is larger than the weights because it also holds the 301 chords and a test clip that the board checks itself against. The main program runs every model but the streaming one, the 256 KB program the one made for it, and the streaming program (`firmware/stream_live`) only the streaming one. [`docs/results.pdf`](../docs/results.pdf) also scores TinyChord-0.70MB-stream, a second streaming model. It was trained and built outside this repository and has no folder here.

## How to read a name

A *tap* is one weight of a filter: a filter makes each output a weighted sum of neighbouring frames.

| Part | Meaning |
|---|---|
| `distilled` | Trained to give the average answer of the five released copies |
| `every4` | Reads every 4th frame. The 31-tap filters of the released model are folded for that rate (nine taps not zero), and training starts from them and fills the other taps too |
| `prune_75_conv25_heads50` | 75% of feed-forward units, 25% of convolution channels and 50% of attention heads removed |
| `rank32`, `mrank32` | Feed-forward last matrices, and the other big matrices, as two thin ones of rank 32. A matrix too small to gain from that stays whole |
| `4bit`, `3bit`, `packed` | Bits for each weight, and stored packed |
| `half` | Every number outside the big matrices as a 16-bit float: row scales, biases, norms and filter taps |
| `cut9` | Filters cut to their middle 9 taps after training |
| `stream_0.17_8bit` | The streaming model: the network of TinyChord-0.17MB (`0.17`), trained to hear only the past, with 8-bit weights. `stream.json` beside it says what it was trained with: 54 past frames for attention, and 9-tap filters that read the frame and the 8 before it |

## Make one

`$PY` is a Python 3.11 with the packages of `requirements.txt`. Run from the top of the repository. Every command also needs ChordFormer's released weights (`TINYCHORD_RELEASED`) and one short sound file that goes into every `data.bin` as its test clip (`TINYCHORD_TEST_CLIP`). `distill.py` also needs the thesis repository (`TINYCHORD_THESIS`) and GuitarSet in `data/guitarset/`. `reexport.py` needs the thesis repository too, for a model with parts removed or low-rank matrices, unless an earlier run has kept its measurements in `eval/cache/`. `tools/paths.py` says where each is looked for if its variable is not set, and [`docs/setup.md`](../docs/setup.md#to-score-a-dataset-or-to-make-models) what each folder has to hold. Neither folder comes with this repository. See [`tools/make_models/`](../tools/make_models/).

The table has a command for three of the models. For the others, the folder's name spells the options: `prune_75_conv25_heads50` is `--feed-forward 75 --convolution 25 --heads 50`, `rank32` and `mrank32` are `--rank 32 --matrix-rank 32`, `3bit` is `--bits 3`, `packed` is `--packed`, and `reexport.py` adds `half` with `--half` and `cut9` with `--cut-kernel 9`. The streaming model was trained and written by code that is not in this repository. Every export also writes `clip_blocks.bin` beside `data.bin`, for debugging; no tool reads it.

| Model | Command |
|---|---|
| `full` | `$PY -I tools/make_models/export_model.py` (does not read the thesis repository) |
| `distilled_every4` | `$PY -I tools/make_models/distill.py --passes 12` |
| `distilled_rank32_mrank32_every4_4bit_packed_half` | `$PY -I tools/make_models/distill.py --passes 12 --bits 4 --packed --rank 32 --matrix-rank 32`, then `$PY -I tools/make_models/reexport.py --bits 4 --packed --half --rank 32 --matrix-rank 32` |
