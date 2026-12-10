# tools/make_models

Turns ChordFormer's released weights into a `data.bin` that the board can run. This is the only place where anything is trained.

```
released weights (PyTorch)
  -> prune.py          optional: remove parts, make matrices low-rank, fold the filters for every 4th frame
  -> distill.py        train the student to give the average answer of the five released copies
                       (it calls prune.py's functions for a student that starts smaller)
  -> export_model.py   round the weights to whole numbers, write data.bin
  -> reexport.py       the same trained model again with fewer bits or smaller floats
```

| File | Input | Output |
|---|---|---|
| `export_model.py` | A model in PyTorch. Run alone, the first released copy | `models/NAME/data.bin`, and `clip_blocks.bin` for debugging |
| `prune.py` | The first released copy, and 20 iReal tunes | A smaller model, exported |
| `distill.py` | The five released copies, 20 iReal tunes, GuitarSet | A trained model, exported. Its float weights in `eval/cache/students/` |
| `reexport.py` | Float weights kept by `distill.py` | The model exported with other storage settings |
| `export_frontend.py` | librosa | `firmware/common/frontend_tables.h`. Run it again in place of editing that file |
| `model_bytes.py` | The name of a model, for example `distilled_every4` | How many bytes each part of its `data.bin` takes |

## What `export_model.py` writes

`data.bin` starts with `TCD2`, then three offsets (where the model, the chord table and the test clip start), the model's size, and the *step*: the model reads every step-th frame. A file that starts with `TCD1` has no step and its model reads every frame; the exporter writes only `TCD2`. Then come the model, the chord table (301 chords, and which class each wants from each group of scores) and a test clip. Big matrices are stored as whole numbers with one scale per row, and the rest as floats (16-bit floats if it is written by `reexport.py --half`). `firmware/common/chordformer.h` reads the model in exactly this order.

## `prune.py`, step by step

```
run the model over 20 tunes and record the mean of each module's hidden numbers, and their covariance
for each module (feed-forward, convolution, attention):
    choose what to remove: the parts that would be missed least once the rest are refit
    remove them, and refit the module's last matrix by least squares
    for feed-forward modules with --rank: make that last matrix two thin ones
if convolution channels were removed: refit those modules once more, on what they compute after the cut
optional: make the other big matrices two thin ones (--matrix-rank)
optional: fold the 31-tap filters for every 4th frame (--every 4)
write the model
```

*Covariance* says how two numbers vary together. *Least squares* picks the matrix whose output is closest to the module's old output, by the sum of the squared differences. With `--matrix-rank`, a matrix too small to gain stays whole. No labels and no training. `--order` chooses how parts are ranked.

## `distill.py`, step by step

```
teacher: run the five released copies over the training audio in 80-second clips, average their probabilities
student: start from the first released copy (or one made smaller by prune.py's functions), its filters folded for every 4th frame
for each pass over the clips:
    for each group of up to four clips of the same length:
        transpose the whole group by one random shift, from -5 to +6 semitones
        loss = cross-entropy of the student's probabilities against the teacher's, over the six groups of scores
        update the student
    measure the loss on the held-out clips, untransposed
keep the pass closest to the teacher on the held-out clips, write the model
```

*Cross-entropy* is a number that is smallest when the student's probabilities equal the teacher's. No chord labels are used, and JSIR is never read. With `--bits` below 8 the student trains with its weights already rounded.

| | Recordings |
|---|---|
| Training | 20 iReal tunes, each as the iReal Pro audio and three MIDI renders, and every GuitarSet take of players 0 to 3 |
| Held out | 20 other iReal tunes, and the accompaniment takes of GuitarSet players 4 and 5 |

The training recordings last 6.9 hours (1.2 of iReal audio, 3.7 of renders, 2.0 of GuitarSet). Each is cut into clips twice, the second time starting half a clip (40 s) later, so `distill.py` prints 10.9 hours in 698 clips.

## Options and what is needed

The comment at the top of `distill.py` and `prune.py` lists their main options, and that of `reexport.py` shows one command. The other options (for example `--rank`, `--fitted` and `--kernel` of `distill.py`, and `--cut-kernel` of `reexport.py`) are only under `--help`.

Run from the top of the repository. `TINYCHORD_RELEASED` and `TINYCHORD_THESIS` say where the two folders are, if they are not beside this repository (`tools/paths.py`). Every export also needs the test clip's sound file, `TINYCHORD_TEST_CLIP`. `export_model.py` alone does not read the thesis repository, and `export_frontend.py` and `model_bytes.py` need neither folder. `distill.py --pop N` adds the audio of the first N songs of the pop set to the training audio.
