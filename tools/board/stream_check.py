"""Check a Daisy that runs the streaming program against the laptop, on a sound file.

  $PY -I tools/board/stream_check.py song.wav

Run from the repo root with the board plugged in and running firmware/stream_live, and the app closed. The file's
sound, at most its first 4 minutes, is sent to the board, which runs it through the streaming chain as if it heard
it. The laptop runs the same samples through the same code (tools/laptop/stream_laptop.cpp). Both print a line
for each change of chord and a fingerprint of every step's scores. This prints whether the fingerprints and the
chord lines are the same, and the time the board took for a step.

A board that was reset has no model: it is sent the streaming model first, and prints the fingerprint of the
model's test clip.

Options:
  --model FOLDER   default stream_0.17_8bit: the streaming model, a folder of models/
  --seconds S      default 240, which is also the most: how much of the file to send
"""
import argparse
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

sys.dont_write_bytecode = True  # leave the model folder untouched
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # tools/, for its other folders: -I leaves it off the path

from board.board_check import exchange, open_board
from paths import REPO

HOP, SAMPLE_RATE = 512, 22050
KEYS, COST = 54, 15.0  # as firmware/stream_live is built (its Makefile)
MOST = 240  # seconds: the board keeps room for 5 minutes of sent sound


# The file's sound as the board takes it: one channel, 22,050 samples a second, 16 bits, cut to whole frames.
def samples_of(path, seconds):
    read = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-t", str(seconds), "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"], capture_output=True)
    if read.returncode != 0: sys.exit("ffmpeg could not read the file: " + read.stderr.decode(errors="replace").strip()[-300:])
    frames = len(read.stdout) // 2 // HOP
    if frames == 0: sys.exit("the file holds less than one frame of sound")
    return read.stdout[:frames * HOP * 2], frames


# What the laptop's build of the streaming chain prints for these samples.
def on_laptop(samples, data, folder):
    program = str(Path(folder) / "stream_laptop")
    subprocess.run(["c++", "-std=c++14", "-O2", "-ffp-contract=off", "-I", str(REPO / "firmware/common"), "-o", program, str(REPO / "tools/laptop/stream_laptop.cpp")], check=True)
    return subprocess.run([program, str(data), str(KEYS), str(COST), "60"], input=samples, capture_output=True, check=True).stdout.decode().splitlines()


# The lines that must be the same on both: each change of chord, and the fingerprint of every step's scores.
def compared(lines):
    return [line.rstrip() for line in lines if line.startswith(("chord ", "stream "))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("--model", default="stream_0.17_8bit")
    parser.add_argument("--seconds", type=float, default=MOST)
    args = parser.parse_args()
    data = REPO / "models" / args.model / "data.bin"
    if not data.exists(): sys.exit(f"there is no {data}")
    samples, frames = samples_of(args.file, min(args.seconds, MOST))

    # Step 1: the laptop
    with tempfile.TemporaryDirectory() as folder: laptop = compared(on_laptop(samples, data, folder))

    # Step 2: the board, which is sent its model first if it has none
    port = open_board()
    lines, _, _ = exchange(port, b"tinychord:stop", 8)
    if any("no model yet" in line for line in lines):
        model = data.read_bytes()
        lines, _, _ = exchange(port, b"tinychord:data" + struct.pack("<II", len(model), zlib.adler32(model)) + model, 60)
        if "data done" not in [line.strip() for line in lines]: sys.exit("the board refused the model: " + " ".join(lines[-2:]))
        for line in lines:
            if line.startswith(("model ", "test clip ")): print(line.strip())
    elif not any("nothing to stop" in line for line in lines):
        sys.exit("the board does not answer as the streaming program. Flash it with: tools/flash.sh stream_live 8")
    lines, sending_s, whole_s = exchange(port, b"tinychord:audio" + struct.pack("<II", frames, 1) + samples, 600)
    board = compared(lines)

    # Step 3: compare
    for line in lines:
        if line.startswith(("step:", "parts a step", "front end, longest")): print("board  " + line.strip())
    print(f"{frames * HOP / SAMPLE_RATE:.1f} s of sound, sent in {sending_s:.1f} s and answered after {whole_s:.1f} s")
    print(f"board:  {max(len(board) - 1, 0)} chord lines, {board[-1] if board else 'no answer'}")
    print(f"laptop: {len(laptop) - 1} chord lines, {laptop[-1]}")
    if board == laptop:
        print("The same: every chord line and the fingerprint of every step's scores.")
    else:
        different = next((i for i, (ours, theirs) in enumerate(zip(board, laptop)) if ours != theirs), min(len(board), len(laptop)))
        print(f"DIFFERENT, first at line {different + 1}:")
        print("  board:  " + (board[different] if different < len(board) else "(no more lines)"))
        print("  laptop: " + (laptop[different] if different < len(laptop) else "(no more lines)"))
        sys.exit(1)
