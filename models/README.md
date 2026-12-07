# models

One folder for each model, and one file in it that the board reads: `data.bin`. Four model files are in git, so that a clone runs and can flash both programs: TinyChord-6.4MB, TinyChord-0.68MB, TinyChord-0.17MB and the model of TinyChord-256KB-5s. The others are made with `tools/make_models/`, which needs ChordFormer's released weights. `full` is ChordFormer's own weights. They came without permission to pass them on, so that file is not in git.

| Folder | Name in the README | Weights | Whole file | In git |
|---|---|---|---|---|
| `distilled_every4` | TinyChord-6.4MB | 6.38 MB | 6.54 MB | yes |
| `distilled_rank32_mrank32_every4_4bit_packed_half` | TinyChord-0.68MB | 0.68 MB | 0.84 MB | yes |
| `distilled_prune_75_conv25_heads50_rank32_mrank32_every4_4bit_packed_half` | 0.39 MB | 0.39 MB | 0.55 MB | no |
| `distilled_prune_93.75_conv75_heads75_rank32_mrank32_every4_4bit_packed_half` | 0.25 MB | 0.25 MB | 0.41 MB | no |
| `distilled_prune_93.75_conv75_heads75_rank24_mrank24_every4_3bit_cut9_packed_half` | TinyChord-0.17MB | 0.17 MB | 0.34 MB | yes |
| `distilled_prune_93.75_conv75_heads75_rank24_mrank24_every4_3bit_cut9_packed` | the model of TinyChord-256KB-5s, floats in 32 bits | 0.23 MB | 0.39 MB | yes |
| `full` | ChordFormer as released (the first released copy), 8-bit weights | 6.38 MB | 7.00 MB | no |

A whole file is larger than the weights because it also holds the 301 chords and a test clip that the board checks itself against.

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

## Make one

`$PY` is a Python 3.11 with the packages of `requirements.txt`. Run from the top of the repository. Every command also needs ChordFormer's released weights (`TINYCHORD_RELEASED`) and one short sound file that goes into every `data.bin` as its test clip (`TINYCHORD_TEST_CLIP`). `distill.py` also needs the thesis repository (`TINYCHORD_THESIS`) and GuitarSet in `data/guitarset/`. `reexport.py` needs the thesis repository too, for a model with parts removed or low-rank matrices, unless an earlier run has kept its measurements in `eval/cache/`. `tools/paths.py` says where each is looked for if its variable is not set. See [`tools/make_models/`](../tools/make_models/).

| Model | Command |
|---|---|
| `full` | `$PY -I tools/make_models/export_model.py` (does not read the thesis repository) |
| `distilled_every4` | `$PY -I tools/make_models/distill.py --passes 12` |
| `distilled_rank32_mrank32_every4_4bit_packed_half` | `$PY -I tools/make_models/distill.py --passes 12 --bits 4 --packed --rank 32 --matrix-rank 32`, then `$PY -I tools/make_models/reexport.py --bits 4 --packed --half --rank 32 --matrix-rank 32` |
