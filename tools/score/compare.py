"""Compare model versions in one results file of tools/score/evaluate.py, recording by recording.

  $PY -I tools/score/compare.py ireal_held clips_80s_pool_4_features_board_attention_16 \
      board_distilled_every4 board_distilled_rank32_mrank32_every4_4bit_packed_half
  $PY -I tools/score/compare.py guitarset_comp clips_80s_pool_4_features_board_attention_16 \
      board_distilled_every4 board_distilled_rank32_mrank32_every4_4bit_packed_half --players 04 05
  $PY -I tools/score/compare.py ireal_held clips_80s_pool_4_features_board_attention_16 \
      board_distilled_every4 clips_20s_pool_4_features_board_attention_16:board_distilled_every4

Run from the repo root. The first version named is the baseline. It prints each version's means under the
thesis's ladder (maj_or_min, true_sevenths) with root and MIREX majmin beside, and its difference from the
baseline taken recording by recording, with the standard error of that difference. A recording a rule cannot
score is left out of that rule, for both versions. A version can come from another results file of the same
dataset, written <file>:<version>, to compare settings.

GuitarSet players 0 to 3 are what the distilled models learned from, so compare distilled models on players 4 and 5.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).absolute().parent.parent.parent
RULES = ["root", "maj_or_min", "true_sevenths", "mirex_majmin"]


# {version: {recording: {rule: score in %}}} from a results file.
def scores_of(path):
    out = {}
    for row in csv.DictReader(open(path)):
        out.setdefault(row["version"], {})[row["recording"]] = {rule: 100 * float(row[rule]) if row[rule] else np.nan for rule in RULES}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("setting", help="the results file in eval/results/<dataset>/, without .csv")
    parser.add_argument("baseline")
    parser.add_argument("versions", nargs="+")
    parser.add_argument("--players", nargs="+", help="GuitarSet: keep only these players' takes, as 04 05")
    parser.add_argument("--leave-out", nargs="+", default=[], help="recordings to leave out: a check of how much one recording carries")
    args = parser.parse_args()
    files, scores = {}, {}
    for version in [args.baseline] + args.versions:
        file, name = version.split(":", 1) if ":" in version else (args.setting, version)
        if file not in files: files[file] = scores_of(REPO / "eval/results" / args.dataset / f"{file}.csv")
        if name not in files[file]: sys.exit(f"{name} is not in {file}.csv. It has: {', '.join(sorted(files[file]))}")
        scores[version] = files[file][name]
    names = sorted(set.intersection(*(set(scores[v]) for v in [args.baseline] + args.versions)))
    if args.players: names = [name for name in names if name[:2] in args.players]
    names = [name for name in names if name not in args.leave_out]

    print(f"{args.dataset}, {args.setting}, {len(names)} recordings{' (left out: ' + ', '.join(args.leave_out) + ')' if args.leave_out else ''}. "
          "Means: root / maj_or_min / true_sevenths (MIREX majmin)")
    for version in [args.baseline] + args.versions:
        means = [np.nanmean([scores[version][n][rule] for n in names]) for rule in RULES]
        line = f"  {version:44s}{means[0]:6.2f} / {means[1]:5.2f} / {means[2]:5.2f} ({means[3]:5.2f})"
        if version != args.baseline:
            line += f"   minus {args.baseline}:"
            for rule in ("maj_or_min", "true_sevenths", "mirex_majmin"):
                d = np.array([scores[version][n][rule] - scores[args.baseline][n][rule] for n in names])
                d = d[~np.isnan(d)]
                line += f"  {rule} {d.mean():+.2f} +- {d.std(ddof=1) / np.sqrt(len(d)):.2f}"
            # the recording whose maj_or_min moved most, which says whether one recording carries the mean
            moved = max(names, key=lambda n: abs(np.nan_to_num(scores[version][n]["maj_or_min"] - scores[args.baseline][n]["maj_or_min"])))
            line += f"  (most: {moved} {scores[version][moved]['maj_or_min'] - scores[args.baseline][moved]['maj_or_min']:+.1f})"
        print(line)
