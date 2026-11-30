"""Where the multiply's time goes on the board.

  $PY -I tools/board/layer_bench.py --model distilled_every4

The board must be running firmware/chordformer with the model named by --model (default distilled_every4).

One layer of each kind, cut to the rows whose weights fit in 64 KB, multiplies the same four frames with the
same weights in four places on the board: read in place from the QSPI flash, in the SDRAM where the network
keeps them, in the AXI SRAM, and in the DTCM, which never waits (firmware/common/layer_bench.h). The laptop
runs the same cut on the same input (tools/board/layer_bench.cpp). Every output must have the same fingerprint on
both machines and in every place.

It prints microseconds per pass of four frames on each machine, the board's cycles per multiply in each
place, and the share of the SDRAM's time that goes away in the DTCM: the time spent waiting on memory. It
saves the rows to eval/results/layer_bench_<model>.csv.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True  # leave the thesis repo and the model folder untouched
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # tools/, for its other folders: -I leaves it off the path

from board.board_check import exchange, open_board
from score.evaluate import REPO

PLACES = ["qspi", "sdram", "sram", "dtcm"]  # the order the board prints them in


# {layer: {"rows", "cols", "packed", "us": [...], "prints": [...]}} from the lines
# "bench <name> rows R cols C packed P us ... prints ...".
def bench_lines(lines):
    out = {}
    for line in lines:
        # libDaisy's logger ends a line it had to cut with "$$" and no line end, so the next line runs into it
        if "$$" in line: sys.exit(f"the board cut a line short, so the next one ran into it:\n{line}")
        words = line.split()
        if len(words) < 9 or words[0] != "bench" or words[2] != "rows": continue
        us_at, prints_at = words.index("us"), words.index("prints")
        out[words[1]] = {"rows": int(words[3]), "cols": int(words[5]), "packed": int(words[7]),
                         "us": [float(w) for w in words[us_at + 1:prints_at]], "prints": words[prints_at + 1:]}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="distilled_every4")
    args = parser.parse_args()
    data = REPO / "models" / args.model / "data.bin"
    if not data.exists(): sys.exit(f"{data.relative_to(REPO)} does not exist")

    # Step 1: the laptop
    with tempfile.TemporaryDirectory() as folder:
        program = str(Path(folder) / "layer_bench")
        subprocess.run(["c++", "-std=c++14", "-O2", "-ffp-contract=off", "-o", program, str(REPO / "tools/board/layer_bench.cpp")], check=True)
        laptop = bench_lines(subprocess.run([program, str(data)], check=True, capture_output=True, text=True).stdout.splitlines())

    # Step 2: the board
    lines, _, _ = exchange(open_board(), b"tinychord:bench", 300)
    board = bench_lines(lines)
    clock = next(int(line.split()[2]) for line in lines if line.startswith("bench clock"))
    for line in lines:
        if "skipped" in line: print(line)

    # Step 3: the table
    rows = []
    print(f"{args.model}: microseconds per pass of 4 frames; the board at {clock / 1e6:.0f} MHz")
    print(f"{'layer':10s}{'rows x cols':>13s}{'packed':>7s}{'laptop':>9s}" + "".join(f"{place:>9s}" for place in PLACES)
          + f"{'cycles per multiply, SDRAM / DTCM':>36s}{'waiting':>9s}  same numbers")
    for name, b in board.items():
        multiplies = 4 * b["rows"] * b["cols"]
        cycles = [us * clock / 1e6 / multiplies for us in b["us"]]
        waiting = (b["us"][1] - b["us"][3]) / b["us"][1]
        same = len(set(b["prints"] + laptop[name]["prints"])) == 1 and (b["rows"], b["cols"]) == (laptop[name]["rows"], laptop[name]["cols"])
        print(f"{name:10s}{b['rows']:>6d} x {b['cols']:<5d}{b['packed']:>6d}{laptop[name]['us'][0]:9.1f}" + "".join(f"{us:9.1f}" for us in b["us"])
              + f"{cycles[1]:27.2f} / {cycles[3]:.2f}{100 * waiting:8.0f}%  {'yes' if same else 'NO'}")
        rows.append({"layer": name, "rows": b["rows"], "cols": b["cols"], "packed": b["packed"], "laptop_us": laptop[name]["us"][0],
                     **{f"board_{place}_us": us for place, us in zip(PLACES, b["us"])},
                     **{f"board_{place}_cycles_per_multiply": c for place, c in zip(PLACES, cycles)}, "same_numbers": int(same)})
    out = REPO / "eval/results" / f"layer_bench_{args.model}.csv"
    out.write_text(",".join(rows[0]) + "\n" + "".join(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in row.values()) + "\n" for row in rows))
    print(f"saved to {out.relative_to(REPO)}")
