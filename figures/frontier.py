"""Draws figures/frontier_size.svg and figures/frontier_speed.svg: every model timed on the board, its
accuracy on the two selection sets against its size, and against its board time. Reads the table
tools/frontier.py writes, so the figures change only when the results do:
  $PY -I tools/frontier.py --csv eval/results/frontier.csv
  python3 figures/frontier.py
The models nothing beats (smaller or faster, and at least as accurate) are joined by a line and named; the
others are grey. Accuracy is the mean of held-out iReal's and GuitarSet players 4 and 5's maj_or_min, the
board's way, which is what choices were made on. Neighbouring points often differ by less than their paired
standard errors. A model stored with 16-bit floats ("_half") runs exactly as fast as its twin, so the speed
figure leaves it out.
"""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "eval/results/frontier.csv"

# Short names for the models that can be on a frontier, and the taught model on the board. Each: the
# label, and where it goes from the dot (dx, dy, anchor) on the size figure and on the speed figure.
NAMES = {
    "distilled_every4": ("on the board", (-10, -13, "end"), (-10, -12, "end")),
    "distilled_rank32_every4_4bit_packed": ("rank-32 readouts, packed", (0, -14, "middle"), (0, -14, "middle")),
    "distilled_prune_75_conv25_heads50_rank32_every4_4bit_packed": ("75 / 25 / 50 removed, rank-32 readouts", (10, 18, "start"), (10, 18, "start")),
    "distilled_rank32_mrank32_every4_4bit_packed": ("every matrix at rank 32", (0, -14, "middle"), (0, -14, "middle")),
    "distilled_rank32_mrank32_every4_4bit_packed_half": ("every matrix at rank 32", (0, -14, "middle"), (0, -14, "middle")),
    "distilled_rank32_mrank24_every4_4bit_packed": ("every matrix at rank 24", (-10, -10, "end"), (-10, -10, "end")),
    "distilled_rank32_mrank24_every4_4bit_packed_half": ("every matrix at rank 24", (-10, -10, "end"), (-10, -10, "end")),
    "distilled_prune_75_conv25_heads50_rank32_mrank32_every4_4bit_packed": ("75 / 25 / 50 removed, the rest rank 32", (10, 18, "start"), (10, 18, "start")),
    "distilled_prune_75_conv25_heads50_rank32_mrank32_every4_4bit_packed_half": ("75 / 25 / 50 removed, the rest rank 32", (10, 18, "start"), (10, 18, "start")),
    "distilled_prune_93.75_conv75_heads75_rank32_mrank32_every4_4bit_packed": ("93.75 / 75 / 75 removed, the rest rank 32", (10, 18, "start"), (10, 18, "start")),
    "distilled_prune_93.75_conv75_heads75_rank32_mrank32_every4_4bit_packed_half": ("93.75 / 75 / 75 removed, the rest rank 32", (10, 18, "start"), (10, 18, "start")),
    "distilled_prune_87.5_conv50_heads50_rank32_every4_4bit_packed": ("87.5 / 50 / 50 removed, rank-32 readouts", (10, 18, "start"), (10, 18, "start")),
    "distilled_prune_93.75_conv75_heads75_rank32_every4_4bit_packed": ("93.75 / 75 / 75 removed, rank-32 readouts", (0, -14, "middle"), (4, -14, "start")),
    "distilled_prune_93.75_conv75_heads75_rank32_every4_4bit_packed_half": ("93.75 / 75 / 75 removed, rank-32 readouts", (0, -14, "middle"), (4, -14, "start")),
}

WIDTH, HEIGHT = 680, 440
LEFT, RIGHT, TOP, BOTTOM = 70, 650, 52, 370
INK, QUIET, GRID, AXIS = "#0b0b0b", "#52514e", "#e4e2dc", "#9c9a92"
ACCENT, OTHER, SURFACE = "#eb6834", "#b9b7b0", "#ffffff"
FONT = "-apple-system, 'Helvetica Neue', Helvetica, Arial, sans-serif"


# One line of text as an SVG element.
def text(x, y, words, anchor="start", size=12, colour=QUIET, weight=400, more=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{colour}"{more}>{words}</text>'


# The rows nothing beats: no other row at least as low in `key` and at least as accurate, and better in one.
def frontier(rows, key):
    points = [(float(r[key]), float(r["selection_maj_or_min"])) for r in rows]
    return {i for i, (c, v) in enumerate(points) if not any(c2 <= c and v2 >= v and (c2 < c or v2 > v) for j, (c2, v2) in enumerate(points) if j != i)}


# One figure: accuracy up, `key` across on a logarithmic axis from low to high with ticks at `ticks`.
def figure(rows, key, low, high, ticks, label, title, which, note):
    best = frontier(rows, key)
    across = lambda v: LEFT + (RIGHT - LEFT) * (math.log(v) - math.log(low)) / (math.log(high) - math.log(low))
    values = [float(r["selection_maj_or_min"]) for r in rows]
    low_y, high_y = math.floor(min(values) - 0.3), math.ceil(max(values) + 0.3)
    up = lambda p: BOTTOM - (BOTTOM - TOP) * (p - low_y) / (high_y - low_y)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img">',
             f"<title>{title}</title>",
             f"<desc>Scatter plot. Across: {label}, on a logarithmic axis. Up: the mean of the two selection sets' maj_or_min in percent. "
             "Orange dots joined by a line are the models nothing beats; grey dots are the others.</desc>",
             f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{SURFACE}"/>']
    for percent in range(low_y, high_y + 1):
        parts.append(f'<line x1="{LEFT}" y1="{up(percent):.1f}" x2="{RIGHT}" y2="{up(percent):.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(text(LEFT - 8, up(percent) + 4, percent, "end"))
    parts.append(f'<line x1="{LEFT}" y1="{BOTTOM}" x2="{RIGHT}" y2="{BOTTOM}" stroke="{AXIS}" stroke-width="1"/>')
    for tick in ticks:
        parts.append(f'<line x1="{across(tick):.1f}" y1="{BOTTOM}" x2="{across(tick):.1f}" y2="{BOTTOM + 5}" stroke="{AXIS}" stroke-width="1"/>')
        parts.append(text(across(tick), BOTTOM + 19, f"{tick:g}", "middle"))
    parts.append(text((LEFT + RIGHT) / 2, BOTTOM + 44, label + " (each doubling is one step)", "middle"))
    parts.append(text(20, (TOP + BOTTOM) / 2, "Selection sets, maj_or_min (%)", "middle", more=f' transform="rotate(-90 20 {(TOP + BOTTOM) / 2:.1f})"'))

    # The frontier: a staircase through the models nothing beats, from the smallest (or fastest) up
    line = sorted((across(float(rows[i][key])), up(float(rows[i]["selection_maj_or_min"]))) for i in best)
    path = [f"M{line[0][0]:.1f} {line[0][1]:.1f}"] + [f"H{x:.1f} V{y:.1f}" for x, y in line[1:]]
    parts.append(f'<path d="{" ".join(path)}" fill="none" stroke="{ACCENT}" stroke-width="2"/>')

    # The dots: the others first, so the frontier's sit on top
    for i in sorted(range(len(rows)), key=lambda i: i in best):
        r, on = rows[i], i in best
        x, y = across(float(r[key])), up(float(r["selection_maj_or_min"]))
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6 if on else 4.5}" fill="{ACCENT if on else OTHER}" stroke="{SURFACE}" stroke-width="2"/>')
        if r["model"] in NAMES and (on or r["model"] == "distilled_every4"):
            name, *places = NAMES[r["model"]]
            dx, dy, anchor = places[which]
            parts.append(text(x + dx, y + dy, name, anchor, 12, INK if on else QUIET))
    parts.append(f'<circle cx="{LEFT + 6}" cy="{TOP - 34}" r="6" fill="{ACCENT}" stroke="{SURFACE}" stroke-width="2"/>')
    parts.append(text(LEFT + 18, TOP - 30, "nothing is " + ("smaller" if which == 0 else "faster") + " and at least as accurate"))
    parts.append(f'<circle cx="{LEFT + 330}" cy="{TOP - 34}" r="4.5" fill="{OTHER}" stroke="{SURFACE}" stroke-width="2"/>')
    parts.append(text(LEFT + 342, TOP - 30, "every other model timed on the board"))
    parts.append(text(LEFT, TOP - 12, note, size=11))
    return "\n".join(parts) + "\n</svg>\n"


# The size figure for a slide (figures/frontier_size_slide.svg): larger type, each frontier model named by its
# file size alone, the taught model ringed, and models below 77 left out. Text 17 px at 680 wide is about
# 24 px on a slide 960 px wide.
def slide_figure(rows):
    size, low, high, low_y, high_y = 17, 0.2, 8, 77, 81
    left, right, top, bottom = 80, 660, 44, 360
    shown = [r for r in rows if float(r["selection_maj_or_min"]) >= low_y]
    best = frontier(shown, "megabytes")
    across = lambda v: left + (right - left) * (math.log(v) - math.log(low)) / (math.log(high) - math.log(low))
    up = lambda p: bottom - (bottom - top) * (p - low_y) / (high_y - low_y)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img">',
             "<title>Accuracy against model size</title>",
             "<desc>Scatter plot. Across: model file in MB, logarithmic. Up: the mean of the two selection sets' maj_or_min. "
             "Orange dots joined by a line are the models nothing smaller beats, named by their size; the ringed dot is the taught model.</desc>",
             f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{SURFACE}"/>']
    for percent in range(low_y, high_y + 1):
        parts.append(f'<line x1="{left}" y1="{up(percent):.1f}" x2="{right}" y2="{up(percent):.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(text(left - 10, up(percent) + 6, percent, "end", size))
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="{AXIS}" stroke-width="1"/>')
    for tick in (0.25, 0.5, 1, 2, 4, 8):
        parts.append(f'<line x1="{across(tick):.1f}" y1="{bottom}" x2="{across(tick):.1f}" y2="{bottom + 6}" stroke="{AXIS}" stroke-width="1"/>')
        parts.append(text(across(tick), bottom + 26, f"{tick:g}", "middle", size))
    parts.append(text((left + right) / 2, bottom + 56, "Model file, MB (each doubling is one step)", "middle", size))
    parts.append(text(22, (top + bottom) / 2, "Selection sets, maj_or_min (%)", "middle", size, more=f' transform="rotate(-90 22 {(top + bottom) / 2:.1f})"'))
    line = sorted((across(float(shown[i]["megabytes"])), up(float(shown[i]["selection_maj_or_min"])), shown[i]) for i in best)
    path = [f"M{line[0][0]:.1f} {line[0][1]:.1f}"] + [f"H{x:.1f} V{y:.1f}" for x, y, _ in line[1:]]
    parts.append(f'<path d="{" ".join(path)}" fill="none" stroke="{ACCENT}" stroke-width="2.5"/>')
    for i in sorted(range(len(shown)), key=lambda i: i in best):
        r, on = shown[i], i in best
        x, y = across(float(r["megabytes"])), up(float(r["selection_maj_or_min"]))
        if r["model"] == "distilled_every4": parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="none" stroke="{INK}" stroke-width="2"/>')
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{7 if on else 5}" fill="{ACCENT if on else OTHER}" stroke="{SURFACE}" stroke-width="2"/>')
    # Each frontier model named by its size, placed where nothing else sits
    places = [(0, 28, "middle"), (10, 26, "start"), (-12, 6, "end"), (0, -16, "middle")]
    for (x, y, r), (dx, dy, anchor) in zip(line, places):
        parts.append(text(x + dx, y + dy, f"{float(r['megabytes']):.2f} MB", anchor, size, INK, 600))
    parts.append(f'<circle cx="{left + 8}" cy="{top - 26}" r="7" fill="{ACCENT}" stroke="{SURFACE}" stroke-width="2"/>')
    parts.append(text(left + 22, top - 20, "nothing smaller is as accurate", size=size))
    parts.append(f'<circle cx="{left + 300}" cy="{top - 26}" r="5" fill="{OTHER}" stroke="{SURFACE}" stroke-width="2"/>')
    parts.append(text(left + 312, top - 20, "other models", size=size))
    parts.append(f'<circle cx="{left + 440}" cy="{top - 26}" r="9" fill="none" stroke="{INK}" stroke-width="2"/>')
    parts.append(text(left + 456, top - 20, "taught model", size=size))
    return "\n".join(parts) + "\n</svg>\n"


if __name__ == "__main__":
    rows = [r for r in csv.DictReader(open(TABLE)) if r["selection_maj_or_min"]]
    out = Path(__file__).resolve().parent
    # On the size figure a model with a 16-bit-float copy is shown by the copy: the same network
    # in a smaller file
    names = {r["model"] for r in rows}
    small = [r for r in rows if r["model"] + "_half" not in names]
    (out / "frontier_size.svg").write_text(figure(small, "megabytes", 0.2, 8, (0.25, 0.5, 1, 2, 4, 8), "Model file, MB",
                                                  "Accuracy against model size", 0,
                                                  "Where a model was also stored with 16-bit floats, only that smaller file is shown."))
    (out / "frontier_size_slide.svg").write_text(slide_figure(small))
    fast = [r for r in rows if not r["model"].endswith("_half")]
    (out / "frontier_speed.svg").write_text(figure(fast, "board_seconds", 0.1, 0.4, (0.1, 0.15, 0.2, 0.3, 0.4),
                                                   "Board seconds for one second of audio, sound to chords", "Accuracy against board time", 1,
                                                   "Front end 0.074 s of every model's time. Files with 16-bit floats run as fast as their twins."))
    print("wrote", out / "frontier_size.svg", "and", out / "frontier_speed.svg")
