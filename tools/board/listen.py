"""Ask the Daisy to record a clip from its own audio input and print the chords it hears.

  $PY -I tools/board/listen.py --seconds 20

Run from the repo root with the board plugged in and running firmware/chordformer. The board records with
its LED on, then turns the sound into a spectrogram, runs the network and the decoder, and prints the chords.
Sound goes into the Pod's line input, and comes out again at its output while it records.

Options:
  --seconds S           default 20. At most 320 for a model that reads every 4th frame and 80 for one that
                        reads every frame; the board refuses what does not fit.
  --pool P              default 4: how many frames read share one attention key. The board uses 4: with a
                        model that reads every 4th frame, one key per 0.37 s of sound, the setting its accuracy
                        was measured with.
  --attention float 16  default 16: attention's products on 16-bit whole numbers
  --shifts N            default 1. With 3 the network runs on the spectrogram as it is and slid a semitone lower
                        and higher, and the answers are averaged: more accurate on jazz, three times the time.
  --tuning              the network's input follows the clip's tuning: it starts a bin higher or lower when
                        the music is a third of a semitone sharp or flat, and the board prints what it found
  --repeat N            default 1: record a clip, print its chords and start the next recording, N times; 0
                        goes on until Ctrl-C. The chords are printed in time since the first recording began,
                        and the board hears nothing while it works out a clip's chords.
"""
import argparse
import struct
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # leave the thesis repo and the model folder untouched
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # tools/, for its other folders: -I leaves it off the path

from board.board_check import MAX_CLIP_FRAMES, asked_for, exchange, open_board, read_answer
from score.evaluate import frames_in

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--pool", type=int, default=4)
    parser.add_argument("--attention", choices=["float", "16"], default="16")
    parser.add_argument("--shifts", type=int, default=1)
    parser.add_argument("--tuning", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    frames = frames_in(args.seconds)
    if frames > MAX_CLIP_FRAMES: sys.exit(f"the board has room for {MAX_CLIP_FRAMES} frames, {MAX_CLIP_FRAMES * 512 / 22050:.0f} s")
    message = b"tinychord:record" + struct.pack("<II", frames, asked_for(args.pool, args.attention, args.shifts, args.tuning))
    port, began, clip = open_board(), time.monotonic(), 0

    while args.repeat == 0 or clip < args.repeat:
        # Step 1: ask the board to record, and wait while it records and works out the chords
        at = time.monotonic() - began
        print(f"the board records for {args.seconds:g} s now, with its LED on" + (f" (clip {clip + 1}, {at:.1f} s in)" if args.repeat != 1 else ""), flush=True)
        lines, _, exchange_s = exchange(port, message, patience=4 * args.seconds + 120)

        # Step 2: print what it measured and the chords it heard, in time since the first recording began
        for line in lines:
            if line.startswith(("recorded", "front end ran", "network ran", "decoder ran")): print(line)
        print(f"answer {exchange_s - args.seconds:.1f} s after the recording ended. Chords (start s, end s, name):")
        for start, end, name in read_answer(lines)["chords"]: print(f"  {at + start:8.3f} {at + end:8.3f}  {name}", flush=True)
        clip += 1
