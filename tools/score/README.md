# tools/score

Measures accuracy on a dataset. The scorer is the thesis repository's, imported and never changed. `TINYCHORD_THESIS` says where it is, and `evaluate.py` also needs ChordFormer as released (`TINYCHORD_RELEASED`) for its features and decoder. Each has a default place beside this repository (`tools/paths.py`).

| File | What it does |
|---|---|
| `evaluate.py` | Predicts the chords of every recording in a dataset and scores them |
| `compare.py` | Compares two models recording by recording, with standard errors |
| `frontier.py` | Lists size, board time and accuracy for models timed on the board. It reads only the `board_check` results of `ireal_held` at 80-second clips and a pool of 4 that are tagged `fw_2026_11_23` (with nothing, b, c or d after it) |
| `guitarset_labels.py` | Writes GuitarSet's chords as `.lab` files. Run it once after unpacking GuitarSet |

## `evaluate.py`, step by step

```
for each recording of the dataset, and each version of the model:
    spectrogram   default: the whole recording with librosa, cut into clips afterwards
                  --features board: cut into clips first, each through the board's front end (audio_features.cpp)
    network       on each clip (run_clips.cpp, or the original PyTorch model)
    decoder       default: over the whole recording. --decode clip: over each clip by itself
    write the chords: eval/predictions/DATASET/SETTING/VERSION/RECORDING.lab
score every prediction with the thesis's scorer
write one row per recording and version: eval/results/DATASET/SETTING.csv
```

The versions by default are three: `board` (the board's code, with `models/full`), and two in PyTorch, `five_folds_clips` and `one_fold_clips`. `--models NAME` adds the board's code on other models, and `--versions` with nothing after it leaves only those. The *pool* (neighbouring frames that share one attention key), 16-bit attention, other spectrograms and `--decode clip` exist only for the board's code.

Predictions are kept and never computed twice. A results file is written again at every run of its setting: for the recordings of that run, with every version whose predictions for all of them are in `eval/predictions/`. Those predictions are not in git. **So do not run a setting with `--limit`, or in a copy without them, if you want to keep its file.**

## Datasets

| Name | What it is | Use |
|---|---|---|
| `jsir` | 210 jazz recordings | Test set |
| `ireal` | 40 rendered jazz charts. `ireal_fit` is every other tune: `prune.py` measures on it and `distill.py` trains on it. `ireal_held` is the rest, for choosing | Choosing |
| `guitarset_comp` | 180 guitar accompaniment takes, scored against the lead sheet | Choosing, on players 4 and 5 (`distill.py` trains on players 0 to 3) |
| `guitarset_comp_played` | The same predictions, scored against the chords worked out from the notes played | Analysis |
| `guitarset_solo` | 180 solos, scored against the backing's chords | Analysis, and `distill.py` trains on players 0 to 3 |

We chose our settings on iReal and GuitarSet, and not on JSIR. But until 23 November 2026 we also scored JSIR while we were still trying designs, including for the model on the board. Since then each model has been fixed first and then scored on JSIR once, with the expected score written down beforehand.

## Settings

A results file is named after its options. `clips_80s_pool_4_features_board_attention_16_decode_clip` is 80-second clips, one attention key for 4 frames read, the board's spectrogram, 16-bit attention, decoding clip by clip.

## Columns

`root`, `maj_or_min`, `triad`, `true_sevenths`, `true_chord`, `jazz5`, `mirex_majmin`, `mirex_sevenths`. Each is the share right of the time its rule can judge. A chord a rule cannot judge (for example `true_sevenths` on a triad) is left out. README files use `maj_or_min` (root and third) and `true_sevenths`.
