"""Speed, size and accuracy for every model timed on the board, and which of them nothing beats.

  $PY -I tools/score/frontier.py [--csv out.csv]

For each model it reads, and computes nothing it cannot read:
  - its size: the bytes of the model part of models/<name>/data.bin (everything the board loads for it);
  - its board time: sound to chords, the board's front end, network and decoder per second of audio, from
    tools/board/board_check.py's results on held-out iReal in 80 s clips (eval/results/ireal_held/, the files
    tagged fw_2026_11_23 with nothing, b, c or d after it; where a model has several, the latest tag counts);
  - its accuracy on the held-out sets, scored the board's way (its code on the laptop, 80 s clips, decoded
    clip by clip): maj_or_min and true_sevenths, the mean over held-out iReal's 20 tunes and over GuitarSet
    players 4 and 5;
  - its JSIR score where a results file holds one (this tool never runs a model on JSIR).

A model is on the speed frontier if no other model is at least as fast and at least as accurate, and better
in one; the same for size. Accuracy here is the mean of the two held-out sets' maj_or_min, which is what
choices were made on.
"""
import argparse
import csv
import re
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # leave the thesis repo and the model folder untouched
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # tools/, for its other folders: -I leaves it off the path

from score.evaluate import HOP, REPO, SAMPLE_RATE

FRAMES_PER_SECOND = SAMPLE_RATE / HOP

BOARD = re.compile(r"board_check_clips_80s_pool_4_features_board_attention_16_(.+)_(fw_2026_11_23[bcd]?)\.csv")
SETTING = "clips_80s_pool_4_features_board_attention_16_decode_clip"


# The bytes of the model part of a model file, as the board loads it.
def size_of(model):
    with open(REPO / "models" / model / "data.bin", "rb") as file: header = file.read(24)
    return struct.unpack("<I", header[8:12])[0]


# Sound to chords on the board, seconds per second of audio, over a results file's clips.
def board_time(path):
    rows = list(csv.DictReader(open(path)))
    seconds = sum(float(row["frames"]) for row in rows) / FRAMES_PER_SECOND
    total = sum(float(row["board_network_ms"]) + float(row["board_frontend_ms"]) + float(row["board_decoder_ms"]) for row in rows)
    return total / 1000 / seconds, len(rows), sum(int(float(row["same_frames"])) for row in rows), sum(int(float(row["frames"])) for row in rows)


# A version's mean maj_or_min and true_sevenths (percent) in a results file, over its recordings,
# keeping only some recordings if `keep` says so. A recording a rule cannot score (no chord in the
# reference it applies to: GuitarSet's triad-only lead sheets for true_sevenths) is left out of that
# rule's mean, as the thesis's scorer leaves it out. None if the file does not hold the version.
def accuracy(path, version, keep=lambda name: True):
    if not path.exists(): return None
    rows = [row for row in csv.DictReader(open(path)) if row["version"] == version and keep(row["recording"])]
    if not rows: return None
    def mean(rule):
        values = [float(row[rule]) for row in rows if row[rule] not in ("", "nan") and float(row[rule]) == float(row[rule])]
        return 100 * sum(values) / len(values) if values else None
    return mean("maj_or_min"), mean("true_sevenths")


# Indices of the points nothing beats: no other point at least as low in cost and at least as
# high in value, and better in one.
def frontier(points):
    return {i for i, (cost, value) in enumerate(points)
            if not any(c <= cost and v >= value and (c < cost or v > value) for j, (c, v) in enumerate(points) if j != i)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()

    # Step 1: every model timed on the board. Where a model has several results files the latest tag counts
    # (the tags sort in the order the programs were built)
    timed, tag_of = {}, {}
    for path in sorted((REPO / "eval/results/ireal_held").glob("board_check_*.csv")):
        match = BOARD.fullmatch(path.name)
        if match and (match.group(1) not in timed or match.group(2) > tag_of[match.group(1)]):
            timed[match.group(1)], tag_of[match.group(1)] = path, match.group(2)

    # Step 2: size, time and accuracy of each
    rows = []
    for model, path in timed.items():
        time, clips, same, frames = board_time(path)
        version = f"board_{model}"
        ireal = accuracy(REPO / "eval/results/ireal_held" / f"{SETTING}.csv", version)
        guitar = accuracy(REPO / "eval/results/guitarset_comp" / f"{SETTING}.csv", version, lambda name: name[:2] in ("04", "05"))
        jsir = accuracy(REPO / "eval/results/jsir" / f"{SETTING}.csv", version)
        rows.append({"model": model, "megabytes": size_of(model) / 1e6, "board_seconds": time, "board_same_frames": f"{same} of {frames}",
                     "ireal_maj_or_min": ireal[0] if ireal else None, "ireal_true_sevenths": ireal[1] if ireal else None,
                     "guitarset_maj_or_min": guitar[0] if guitar else None, "guitarset_true_sevenths": guitar[1] if guitar else None,
                     "selection_maj_or_min": (ireal[0] + guitar[0]) / 2 if ireal and guitar else None,
                     "jsir_maj_or_min": jsir[0] if jsir else None, "jsir_true_sevenths": jsir[1] if jsir else None})

    # Step 3: the frontiers, among the models scored on both held-out sets
    scored = [row for row in rows if row["selection_maj_or_min"] is not None]
    for key, mark in (("board_seconds", "fast"), ("megabytes", "small")):
        best = frontier([(row[key], row["selection_maj_or_min"]) for row in scored])
        for i, row in enumerate(scored): row[f"frontier_{mark}"] = i in best

    # Step 4: the table, fastest first
    number = lambda value, width, places: f"{value:{width}.{places}f}" if value is not None else " " * (width - 1) + "-"
    print("Board: sound to chords, s per second of audio (80 s clips). Held-out sets: maj_or_min / true_sevenths, the board's way.")
    print("Frontier: F = nothing is faster and at least as accurate, S = nothing is smaller and at least as accurate.")
    print(f"{'model':58s}{'MB':>7s}{'board':>8s}{'held-out iReal':>16s}{'GuitarSet 4-5':>16s}{'both':>7s}{'JSIR':>14s}  frontier")
    for row in sorted(rows, key=lambda row: row["board_seconds"]):
        marks = ("F" if row.get("frontier_fast") else " ") + ("S" if row.get("frontier_small") else " ")
        pair = lambda a, b: (number(a, 7, 1) + " /" + number(b, 6, 1)) if a is not None else " " * 13 + "-"
        print(f"{row['model']:58s}{row['megabytes']:7.2f}{row['board_seconds']:8.3f}  {pair(row['ireal_maj_or_min'], row['ireal_true_sevenths'])} "
              f"{pair(row['guitarset_maj_or_min'], row['guitarset_true_sevenths'])}{number(row['selection_maj_or_min'], 7, 1)} "
              f"{pair(row['jsir_maj_or_min'], row['jsir_true_sevenths'])}  {marks}")
    if args.csv:
        args.csv.write_text(",".join(rows[0]) + "\n" + "".join(",".join("" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value) for value in row.values()) + "\n" for row in rows))
        print(f"saved to {args.csv}")
