"""The results in one command: ./reproduce

It does what a clone can do, with no board and nothing outside this repository:

  1. It makes a test sound of 24 chords and has every model in git name them on this computer, in the
     board's code built for it, at the clip lengths of the README's table. This is a check that the
     models run here and not a score: the sound is plain tones, not music.
  2. It works out the README's two tables of scores again, from the results files in eval/results/
     that hold one row for each recording, and says where a number is not the README's.
  3. It writes both to eval/own/reproduce/results.md.

It leaves with 0 if every model named the test sound's chords and every number is the README's, and with 1
if not.

It does not score a dataset from its audio. tools/score/evaluate.py does, and needs the datasets' audio and
two folders that are not public (docs/setup.md). It does not measure time or memory on the board either:
tools/board/board_check.py does, and needs a Daisy Pod.
"""
import csv
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

REPO = Path(__file__).absolute().parent.parent
OUT = REPO / "eval/own/reproduce"
SAMPLE_RATE = 22050
C = "distilled_prune_93.75_conv75_heads75_"

# The test sound: these eight chords three times over, four seconds each, 96 s in all. Each chord is the
# notes listed (as MIDI numbers, 60 is middle C), and each note is six harmonics that fall off.
CHORD_SECONDS = 4.0
NOTES = {"C:maj": (48, 60, 64, 67), "A:min": (45, 57, 60, 64), "F:maj": (41, 53, 57, 60), "G:maj": (43, 55, 59, 62),
         "D:min7": (50, 62, 65, 69, 72), "G:7": (43, 55, 59, 62, 65), "C:maj7": (48, 60, 64, 67, 71), "E:min": (52, 64, 67, 71)}
WRITTEN = list(NOTES) * 3

# The models in git that take clips, as (name, folder of models/, clip seconds): the rows of the README's
# table that a clone has the model file for. The streaming model takes no clips and is run after them.
CLIP_MODELS = [
    ("TinyChord-6.4MB-80s", "distilled_every4", 80),
    ("TinyChord-0.68MB-80s", "distilled_rank32_mrank32_every4_4bit_packed_half", 80),
    ("TinyChord-0.17MB-80s", f"{C}rank24_mrank24_every4_3bit_cut9_packed_half", 80),
    ("TinyChord-6.4MB-5s", "distilled_every4", 5),
    ("TinyChord-0.68MB-5s", "distilled_rank32_mrank32_every4_4bit_packed_half", 5),
    ("TinyChord-256KB-5s", f"{C}rank24_mrank24_every4_3bit_cut9_packed", 5),
]
STREAM_MODEL = ("TinyChord-0.38MB-stream", "stream_0.17_8bit")

# The rows of the README's two tables: (the row's name in the README, results file, version in that file).
# A results file is eval/results/<dataset>/<file>.csv, one row for each recording and version.
CLIPS_80, CLIPS_5 = "clips_80s_pool_4_features_board_attention_16_decode_clip", "clips_5s_pool_4_features_board_read_attention_16_decode_clip"
ROWS = [
    ("ChordFormer as released, 20-second clips", "clips_20s", "board"),
    ("TinyChord-6.4MB-80s", CLIPS_80, "board_distilled_every4"),
    ("TinyChord-0.68MB-80s", CLIPS_80, "board_distilled_rank32_mrank32_every4_4bit_packed_half"),
    ("TinyChord-0.17MB-80s", CLIPS_80, f"board_{C}rank24_mrank24_every4_3bit_cut9_packed_half"),
    ("TinyChord-6.4MB-5s", CLIPS_5, "board_distilled_every4"),
    ("TinyChord-0.68MB-5s", CLIPS_5, "board_distilled_rank32_mrank32_every4_4bit_packed_half"),
    ("TinyChord-256KB-5s", CLIPS_5, f"board_{C}rank24_mrank24_every4_3bit_cut9_packed"),
    ("Laptop: one released copy of ChordFormer, whole recordings", "clips_100000s", "board"),
    ("Laptop: the five released copies averaged, whole recordings", "whole", "five_folds_whole"),
]
# (heading, dataset, the scores it gives, the words of its header row in the README that no other table has)
TABLES = [
    ("JSIR, 210 jazz recordings", "jsir", ("maj_or_min", "true_sevenths"), "Seventh chords"),
    ("osu2017, 139 pop, anime and game songs", "osu2017", ("maj_or_min",), "139 pop songs"),
]
SCORE_NAMES = {"maj_or_min": "Root and major/minor", "true_sevenths": "Seventh chords"}


# The test sound as floats between -1 and 1.
def test_sound():
    t = np.arange(int(CHORD_SECONDS * SAMPLE_RATE)) / SAMPLE_RATE
    fade = np.minimum(1, np.minimum(t, CHORD_SECONDS - t) / 0.02)  # 20 ms in and out, so that no chord starts with a click
    chords = {}
    for name, notes in NOTES.items():
        sound = sum(np.sin(2 * np.pi * 440 * 2 ** ((note - 69) / 12) * k * t) / k for note in notes for k in range(1, 7))
        chords[name] = 0.2 * fade * sound / np.abs(sound).max()
    return np.concatenate([chords[name] for name in WRITTEN])


# The root of a chord name and whether its third is major or minor: ("G", "major") for G:7. None for a
# name with neither, such as N (no chord) or a suspended chord.
def root_and_third(name):
    if ":" not in name: return None
    root, kind = name.split(":", 1)
    if kind.startswith("min"): return root, "minor"
    if kind.startswith("maj") or kind[0].isdigit(): return root, "major"
    return None


# What a model named for each written chord: the name it gave for most of that chord's four seconds.
# rows are (start, end, name).
def named_for_each(rows):
    named = []
    for i in range(len(WRITTEN)):
        first, last, seconds = i * CHORD_SECONDS, (i + 1) * CHORD_SECONDS, {}
        for start, end, name in rows:
            seconds[name] = seconds.get(name, 0.0) + max(0.0, min(end, last) - max(start, first))
        named.append(max(seconds, key=seconds.get) if seconds else "N")
    return named


# One model's line of the check: how many of the 24 chords it named with the right root and third, how
# many of the 9 seventh chords it named with their seventh, and what it named where it was not the written chord.
def checked(name, clips, rows, seconds):
    named = named_for_each(rows)
    sevenths = [i for i, written in enumerate(WRITTEN) if written[-1] == "7"]
    return {"model": name, "clips": clips, "seconds": seconds,
            "thirds": sum(root_and_third(n) == root_and_third(w) for n, w in zip(named, WRITTEN)),
            "sevenths": sum(named[i] == WRITTEN[i] for i in sevenths), "of_sevenths": len(sevenths),
            "other": sorted({f"{n} for {w}" for n, w in zip(named, WRITTEN) if n != w})}


# Step 1 for a model that takes clips: ./chords --terminal on the test sound, with no board. Returns the
# chords it wrote and the seconds its front end, network and decoder took on this computer.
def run_clip_model(sound, folder, clip_seconds):
    out = OUT / f"{folder}_{clip_seconds}s"
    ran = subprocess.run([str(REPO / "chords"), "--terminal", str(sound), "--laptop", "--no-open", "--model", folder, "--clip-seconds", str(clip_seconds), "--out", str(out)],
                         env={**os.environ, "TINYCHORD_PYTHON": sys.executable}, capture_output=True, text=True)
    if ran.returncode != 0: sys.exit(f"./chords --terminal did not run for {folder}:\n{ran.stdout}{ran.stderr}")
    took = re.search(r"on the laptop in ([0-9.]+) s", ran.stdout)
    rows = [(float(start), float(end), name) for start, end, name in (line.split() for line in (out / f"{sound.stem}.lab").read_text().splitlines() if line.strip())]
    return rows, float(took.group(1)) if took else math.nan


# Step 1 for the streaming model: the streaming program's chain built for this computer (tools/laptop/README.md),
# fed the test sound a sample at a time. It prints "chord <seconds> <name>" each time the chord shown changes.
def run_stream_model(samples, folder, total_seconds):
    program = OUT / "stream_laptop"
    built = subprocess.run(["c++", "-std=c++14", "-O2", "-ffp-contract=off", "-I", str(REPO / "firmware/common"), "-o", str(program), str(REPO / "tools/laptop/stream_laptop.cpp")], capture_output=True, text=True)
    if built.returncode != 0: sys.exit("tools/laptop/stream_laptop.cpp did not build:\n" + built.stderr[-800:])
    began = time.monotonic()
    ran = subprocess.run([str(program), str(REPO / "models" / folder / "data.bin"), "54", "15", "60"], input=samples.tobytes(), capture_output=True)
    took = time.monotonic() - began
    if ran.returncode != 0: sys.exit("stream_laptop did not run:\n" + ran.stderr.decode(errors="replace")[-800:])
    changes = [(float(words[1]), words[2]) for words in (line.split() for line in ran.stdout.decode().splitlines()) if len(words) == 3 and words[0] == "chord"]
    return [(start, changes[i + 1][0] if i + 1 < len(changes) else total_seconds, name) for i, (start, name) in enumerate(changes)], took


# {version: {score: the mean over the recordings that have it, in %}} and the number of recordings, from a results file.
def means_in(path, scores):
    found = {}
    for row in csv.DictReader(open(path, newline="")):
        for score in scores:
            if row[score] not in ("", "nan"): found.setdefault(row["version"], {}).setdefault(score, []).append(100 * float(row[score]))
    return {version: {score: (sum(values) / len(values), len(values)) for score, values in by_score.items()} for version, by_score in found.items()}


# {row name: the scores the README prints for it, as text} for the table of the README whose header row has
# the given words. The scores are the row's last cells.
def readme_rows(header_words, how_many):
    rows, inside = {}, False
    for line in (REPO / "README.md").read_text().splitlines():
        if not line.startswith("|"): inside = False
        elif line.startswith("| Model"): inside = header_words in line
        elif inside and not line.startswith("|---"):
            cells = [cell.strip().strip("*") for cell in line.strip().strip("|").split("|")]
            rows[cells[0]] = cells[-how_many:]
    return rows


if __name__ == "__main__":
    import soundfile
    OUT.mkdir(parents=True, exist_ok=True)
    report, ok = ["# TinyChord: what `./reproduce` found", ""], True

    def say(line=""):
        print(line, flush=True)

    # Step 1: every model in git names the chords of the test sound on this computer
    sound_file, total_seconds = OUT / "test_sound.wav", len(WRITTEN) * CHORD_SECONDS
    sound = test_sound()
    soundfile.write(sound_file, sound, SAMPLE_RATE, subtype="PCM_16")
    say("Step 1 of 2. The models in git, run on this computer in the board's code.")
    say(f"The test sound is {len(WRITTEN)} chords of {CHORD_SECONDS:g} s, plain tones: {' '.join(NOTES)}, three times. A check that the models run here, not a score.")
    say()
    lines = []
    for name, folder, clip_seconds in CLIP_MODELS:
        say(f"  {name} ...")
        rows, took = run_clip_model(sound_file, folder, clip_seconds)
        lines.append(checked(name, f"{clip_seconds} s", rows, took))
    say(f"  {STREAM_MODEL[0]} ...")
    rows, took = run_stream_model(np.round(sound * 32767).astype("<i2"), STREAM_MODEL[1], total_seconds)
    lines.append(checked(STREAM_MODEL[0], "none", rows, took))
    say()
    head = ["Model", "Clips", f"Root and major/minor right, of {len(WRITTEN)} chords", f"Seventh named, of {lines[0]['of_sevenths']} seventh chords", f"This computer's time for the {total_seconds:g} s", "Named otherwise"]
    table = [[l["model"], l["clips"], str(l["thirds"]), str(l["sevenths"]), "not printed" if math.isnan(l["seconds"]) else f"{l['seconds']:.1f} s", ", ".join(l["other"]) or "nothing"] for l in lines]
    widths = [max(len(row[i]) for row in [head] + table) for i in range(len(head))]
    for row in [head] + table: say("  " + "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
    wrong = [l["model"] for l in lines if l["thirds"] != len(WRITTEN)]
    ok = ok and not wrong
    say()
    say("  " + (f"NOT every chord's root and third were named by: {', '.join(wrong)}." if wrong else "Every model named the root and the major or minor third of every chord."))
    say(f"  The sound, each model's chords and a page that plays them are in {OUT.relative_to(REPO)}/.")
    report += ["## The models in git, run on this computer", "",
               f"The test sound is {len(WRITTEN)} chords of {CHORD_SECONDS:g} s each, plain tones: {' '.join(NOTES)}, three times. This is a check that the models run here, not a score.", "",
               "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(row) + " |" for row in table] + [""]

    # Step 2: the README's two tables, worked out again from the results files
    say()
    say("Step 2 of 2. The README's tables, worked out again from the results files in eval/results/.")
    report += ["## The README's tables, worked out again", "", "Each score is the mean over the recordings, in %, from the results file named. A results file has one row for each recording.", ""]
    differ = []
    for heading, dataset, scores, header_words in TABLES:
        printed = readme_rows(header_words, len(scores))
        head = ["Model"] + [SCORE_NAMES[score] for score in scores] + ["The README", "Recordings", "Results file"]
        table = []
        for name, file, version in ROWS:
            path = REPO / "eval/results" / dataset / f"{file}.csv"
            if name not in printed: continue  # the pop table has no row for one released copy
            found = means_in(path, scores).get(version, {}) if path.exists() else {}
            if len(found) != len(scores):
                differ.append(f"{name}, {dataset}: {path.relative_to(REPO)} {'has no ' + version if path.exists() else 'is missing'}")
                continue
            ours = [f"{found[score][0]:.1f}" for score in scores]
            if ours != printed[name]: differ.append(f"{name}, {dataset}: {' / '.join(ours)} here, {' / '.join(printed[name])} in the README")
            table.append([name] + ours + ["the same" if ours == printed[name] else " / ".join(printed[name]), str(found[scores[0]][1]), f"{dataset}/{file}.csv"])
        missing = [name for name in printed if name not in [row[0] for row in ROWS]]
        if missing: differ.append(f"{dataset}: the README has rows this tool does not know: {', '.join(missing)}")
        say()
        say(f"  {heading}")
        widths = [max(len(row[i]) for row in [head] + table) for i in range(len(head))]
        for row in [head] + table: say("  " + "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
        report += [f"### {heading}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(row) + " |" for row in table] + [""]
    ok = ok and not differ
    say()
    say("  " + ("NOT the README's:\n    " + "\n    ".join(differ) if differ else "Every number is the README's."))
    report += ["Not the README's: " + "; ".join(differ) + "." if differ else "Every number is the README's.", ""]

    # What a clone cannot do
    cannot = ["Not done here, because a clone cannot:",
              "- score a dataset from its audio (`tools/score/evaluate.py`): it needs the datasets' audio and two folders that are not public;",
              "- measure time and memory on the board (`tools/board/board_check.py`): it needs a Daisy Pod.",
              "`docs/setup.md` says what each needs."]
    say()
    for line in cannot: say(line.replace("`", ""))
    report += cannot
    (OUT / "results.md").write_text("\n".join(report) + "\n")
    say()
    say(f"Written to {(OUT / 'results.md').relative_to(REPO)}.")
    sys.exit(0 if ok else 1)
