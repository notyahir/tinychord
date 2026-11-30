"""Draws figures/repo_map.svg: the whole repo in one picture, for the guide (guide/guide.md), in the look of
the other diagrams in figures/. The boxes, their words and their places are written out below; change them
here and run this again:
  python3 figures/repo_map.py
Look at the result before keeping it: text that outgrows its box is not caught.
"""
from pathlib import Path

FONT = "-apple-system, 'Helvetica Neue', Helvetica, Arial, sans-serif"
INK = "#5F5E5A"
LOOKS = {  # fill, stroke, title, sub
    "code": ("#EEEDFE", "#534AB7", "#3C3489", "#534AB7"),
    "model": ("#E1F5EE", "#0F6E56", "#085041", "#0F6E56"),
    "tool": ("#F1EFE8", "#5F5E5A", "#2C2C2A", "#5F5E5A"),
    "machine": ("#FFFFFF", "#2C2C2A", "#2C2C2A", "#5F5E5A"),
    "outside": ("#FFFFFF", "#5F5E5A", "#2C2C2A", "#5F5E5A"),
}
W, H = 680, 486
out = []


# Adds one line of text.
def text(x, y, words, size=12, weight=400, fill=INK, anchor="middle"):
    out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" dominant-baseline="central" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{fill}">{words}</text>')


# Adds a rounded box with a title and smaller lines under it, centred.
def box(x, y, w, h, look, title, *subs):
    fill, stroke, ink, soft = LOOKS[look]
    width = 1 if look in ("machine", "outside") else 0.5
    dashes = ' stroke-dasharray="4 3"' if look == "outside" else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" stroke-width="{width}" fill="{fill}" stroke="{stroke}"{dashes} />')
    lines = 1 + len(subs)
    first = y + h / 2 - (lines - 1) * 9
    text(x + w / 2, first, title, 14, 500, ink)
    for k, sub in enumerate(subs):
        text(x + w / 2, first + 19 + 17 * k, sub, 12, 400, soft)


# Adds a line through the points that ends in an arrowhead.
def arrow(points):
    path = "M" + " L".join(f"{x} {y}" for x, y in points)
    out.append(f'<path d="{path}" marker-end="url(#arrow)" stroke="{INK}" fill="none" stroke-width="1.5" stroke-linejoin="round" />')


out.append(f'<svg width="{W}" viewBox="0 0 {W} {H}" role="img" xmlns="http://www.w3.org/2000/svg" height="{H}">')
out.append("<title>The whole repo in one picture</title>")
out.append("<desc>Top: the job, written once in firmware/common: frontend.h turns sound into features, chordformer.h turns features into scores, decoder.h turns scores into chord names. "
           "Middle: that code is compiled twice, for the Daisy Pod (firmware/chordformer) and for the laptop (tools/run_clips.cpp and tools/audio_features.cpp), and board_check.py and evaluate.py compare and score what the two give. "
           "Below: both machines read the same model file, models/NAME/data.bin, flashed to the board by flash.sh and read as a file on the laptop. "
           "Bottom: the model file is made from the released models by prune.py and distill.py, and written by export_model.py.</desc>")
out.append(f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M2 1L8 5L2 9" fill="none" stroke="{INK}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" /></marker></defs>')
out.append(f'<rect width="{W}" height="{H}" fill="#FFFFFF" />')

# The shared code: a frame with the three steps inside
out.append(f'<rect x="40" y="16" width="600" height="104" rx="8" stroke-width="0.5" fill="#FFFFFF" stroke="#534AB7" stroke-dasharray="4 3" />')
text(56, 34, "firmware/common/: the job, written once in C++", 12, 500, "#3C3489", "start")
box(56, 50, 172, 56, "code", "frontend.h", "sound to features")
box(254, 50, 172, 56, "code", "chordformer.h", "features to scores")
box(452, 50, 172, 56, "code", "decoder.h", "scores to chord names")
arrow([(231, 78), (250, 78)])
arrow([(429, 78), (448, 78)])

# Compiled twice
arrow([(135, 120), (135, 160)])
arrow([(545, 120), (545, 160)])
text(145, 141, "compiled for the board", anchor="start")
text(535, 141, "compiled for the laptop", anchor="end")

# The two machines, and the tools that judge what they give
box(40, 164, 190, 76, "machine", "Daisy Pod", "firmware/chordformer/", "sound in, chord names out")
box(255, 164, 170, 76, "tool", "Compare and score", "board_check.py: both", "evaluate.py: datasets")
box(450, 164, 190, 76, "machine", "Laptop", "tools/run_clips.cpp", "same code, about 50x faster")
arrow([(233, 202), (251, 202)])
arrow([(447, 202), (429, 202)])

# Both read one model file
arrow([(135, 284), (135, 244)])
arrow([(545, 284), (545, 244)])
text(145, 263, "flashed by flash.sh", anchor="start")
text(535, 263, "read as a file", anchor="end")
box(40, 284, 600, 58, "model", "models/NAME/data.bin", "weights as whole numbers, the decoder's 301 chords, a test clip with PyTorch's answers")

# How the model file is made
arrow([(545, 382), (545, 346)])
box(40, 382, 190, 58, "outside", "Released models", "outside this repo, read only")
box(255, 382, 170, 58, "tool", "prune.py, distill.py", "remove parts, teach")
box(450, 382, 190, 58, "tool", "export_model.py", "round weights, write the file")
arrow([(233, 411), (251, 411)])
arrow([(428, 411), (446, 411)])

# Legend
legend = [("code", "the shared C++", 40), ("machine", "a machine that runs it", 177), ("model", "the model file", 348), ("tool", "Python tools on the laptop", 477)]
for look, words, x in legend:
    fill, stroke, _, _ = LOOKS[look]
    out.append(f'<rect x="{x}" y="460" width="12" height="12" rx="2" stroke-width="{1 if look == "machine" else 0.5}" fill="{fill}" stroke="{stroke}" />')
    text(x + 20, 466, words, anchor="start")

out.append("</svg>")
(Path(__file__).resolve().parent / "repo_map.svg").write_text("\n".join(out) + "\n", encoding="utf-8")
