"""Draws the three figures made for the guide (guide/): one block of the network, where the board's time goes,
and what sits in which of the board's memories.

  figures/one_block.svg      a diagram. Its words are written out below.
  figures/time_by_stage.svg  a chart. Its numbers are read from two results files of tools/board_check.py:
                             the model as released on 20 s clips, and the model on the board on 80 s clips.
  figures/memory_map.svg     a diagram. Its sizes are read from the program's build, the model's file and the
                             board's own memory report in the second of those results files.

Run it from the repo root, then look at the three files before keeping them: text that outgrows its box is
not caught.
  python3 figures/guide.py
"""
import csv
import struct
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FONT = "-apple-system, 'Helvetica Neue', Helvetica, Arial, sans-serif"
INK, SOFT, MUTED, GRID, LINE = "#15181C", "#3F4651", "#5F6672", "#D9DDE3", "#5F5E5A"
BLUE, RUST, GREEN = "#1F5FA8", "#B5471B", "#15805F"
TINTS = {"blue": ("#E3ECF7", BLUE), "green": ("#DFF0E9", GREEN), "rust": ("#F7E6DD", RUST), "grey": ("#F1EFE8", LINE), "purple": ("#EEEDFE", "#534AB7"),
         "model": ("#E1F5EE", "#0F6E56")}

RELEASED = REPO / "eval/results/jsir/board_check_clips_20s.csv"  # timings only: four 20 s clips, the model as released
DEPLOYED = REPO / "eval/results/ireal_held/board_check_clips_80s_pool_4_features_board_attention_16_distilled_every4_fw_2026_11_23d.csv"
STAGES = ["frontend", "feed_forward", "convolution", "attention"]


# One line of text as an SVG element.
def text(x, y, words, size=12, weight=400, fill=INK, anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" dominant-baseline="central" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{fill}">{words}</text>'


def box(x, y, w, h, look, lines, sizes=(13, 11.5), first=None):
    """A rounded box with a title and smaller lines under it, centred."""
    fill, stroke = TINTS[look]
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" stroke-width="0.75" fill="{fill}" stroke="{stroke}" />']
    top = first if first is not None else y + h / 2 - (len(lines) - 1) * 8
    for k, line in enumerate(lines):
        out.append(text(x + w / 2, top + 16 * k + (2 if k else 0), line, sizes[0] if k == 0 else sizes[1], 600 if k == 0 else 400, INK if k == 0 else SOFT, "middle"))
    return out


# A line through the points that ends in an arrowhead.
def arrow(points):
    path = "M" + " L".join(f"{x} {y}" for x, y in points)
    return f'<path d="{path}" marker-end="url(#arrow)" stroke="{LINE}" fill="none" stroke-width="1.5" stroke-linejoin="round" />'


# Writes the parts as figures/<name>, under a title and a description.
def svg(name, width, height, title, described, parts):
    head = [f'<svg width="{width}" viewBox="0 0 {width} {height}" role="img" xmlns="http://www.w3.org/2000/svg" height="{height}">',
            f"<title>{title}</title>", f"<desc>{described}</desc>",
            f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M2 1L8 5L2 9" fill="none" stroke="{LINE}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" /></marker></defs>',
            f'<rect width="{width}" height="{height}" fill="#FFFFFF" />']
    (REPO / "figures" / name).write_text("\n".join(head + parts + ["</svg>"]) + "\n", encoding="utf-8")


def one_block():
    """One block: the stream runs left to right, and each module reads it and adds its result back."""
    parts, stream = [], 66
    modules = [("blue", ["Feed-forward", "normalise", "256 to 1,024", "SiLU", "1,024 to 256", "add half"]),
               ("green", ["Convolution", "normalise", "256 to 512, gate", "31 taps along time", "norm over the clip", "256 to 256, add"]),
               ("rust", ["Attention", "normalise", "query, key, value", "16 heads look", "across the clip", "256 to 256, add"]),
               ("blue", ["Feed-forward", "normalise", "256 to 1,024", "SiLU", "1,024 to 256", "add half"])]
    parts.append(text(40, 34, "the stream: 256 numbers for each frame", 12, 400, SOFT))
    parts.append(text(668, 34, "to the next block", 12, 400, SOFT, "end"))
    parts.append(arrow([(40, stream), (668, stream)]))
    for k, (look, lines) in enumerate(modules):
        x, read, back = 44 + 138 * k, 44 + 138 * k + 28, 44 + 138 * k + 96
        parts += box(x, 116, 124, 126, look, lines, first=136)
        parts.append(f'<circle cx="{read}" cy="{stream}" r="3" fill="{LINE}" />')
        parts.append(arrow([(read, stream), (read, 112)]))
        parts.append(arrow([(back, 116), (back, stream + 13)]))
        parts.append(f'<circle cx="{back}" cy="{stream}" r="10" fill="#FFFFFF" stroke="{LINE}" stroke-width="1.5" />')
        parts.append(f'<path d="M{back - 5} {stream} H{back + 5} M{back} {stream - 5} V{stream + 5}" stroke="{LINE}" stroke-width="1.5" />')
    parts += box(598, stream - 13, 44, 26, "grey", ["norm"], sizes=(11.5, 11.5))
    svg("one_block.svg", 680, 262, "One block of the network",
        "A line, the stream of 256 numbers for each frame, runs from left to right. Four modules hang below it: feed-forward, convolution, attention, "
        "feed-forward. Each reads the stream, computes its result and adds it back. After the last one the stream is normalised and goes to the next block.", parts)


def per_second(path):
    """Each stage's board seconds for one second of sound, from one results file of tools/board_check.py."""
    rows = list(csv.DictReader(open(path)))
    seconds = sum(float(row["frames"]) for row in rows) * 512 / 22050
    stages = {stage: sum(float(row[f"board_{stage}_ms"]) for row in rows) / 1000 / seconds for stage in STAGES + ["output", "decoder", "network"] if f"board_{stage}_ms" in rows[0]}
    stages["all"] = stages.get("frontend", 0.0) + stages["network"] + stages["decoder"]
    return stages


def time_by_stage():
    """Two bars for each stage: the model as released, and the model on the board."""
    released, deployed = per_second(RELEASED), per_second(DEPLOYED)
    left, right, top, pitch, thick = 150, 606, 74, 48, 15
    across = lambda value: left + (right - left) * value / 2.25
    parts = []

    def bar(y, value, colour):
        w = across(value) - left
        r = min(4.0, w / 2)
        return f'<path d="M{left} {y} H{left + w - r:.1f} a{r} {r} 0 0 1 {r} {r} V{y + thick - r:.1f} a{r} {r} 0 0 1 -{r} {r} H{left} Z" fill="{colour}" />'

    # the legend: two series
    parts.append(f'<rect x="{left}" y="16" width="12" height="12" rx="2" fill="{BLUE}" />')
    parts.append(text(left + 20, 22, "as released: fold 0, 20 s clips, a key for every frame"))
    parts.append(f'<rect x="{left}" y="36" width="12" height="12" rx="2" fill="{RUST}" />')
    parts.append(text(left + 20, 42, "on the board now: the taught model, 80 s clips, every 4th frame"))

    rows = [("Front end", "frontend"), ("Feed-forward", "feed_forward"), ("Convolution", "convolution"), ("Attention", "attention"), ("In all", "all")]
    bottom = top + pitch * len(rows) + 6
    for tick in (0, 0.5, 1, 1.5, 2):
        parts.append(f'<line x1="{across(tick):.1f}" y1="{top - 8}" x2="{across(tick):.1f}" y2="{bottom}" stroke="{MUTED if tick == 1 else GRID}" stroke-width="1" />')
        parts.append(text(across(tick), bottom + 14, f"{tick:g}", 12, 400, MUTED, "middle"))
    parts.append(text(across(1) + 6, top - 2, "real time", 11.5, 400, MUTED))
    parts.append(f'<line x1="40" y1="{top + pitch * 4 - 5}" x2="{right}" y2="{top + pitch * 4 - 5}" stroke="{GRID}" stroke-width="1" />')
    for k, (name, stage) in enumerate(rows):
        y = top + pitch * k + 4
        parts.append(text(left - 12, y + thick + 1, name, 12.5, 600 if stage == "all" else 400, INK, "end"))
        if stage in released:
            parts.append(bar(y, released[stage], BLUE))
            parts.append(text(across(released[stage]) + 6, y + thick / 2, f"{released[stage]:.2f}"))
            if stage == "all": parts.append(text(left + 8, y + thick / 2 + 0.5, "the network alone: a laptop made its input", 11.5, 400, "#FFFFFF"))
        else:
            parts.append(text(left + 6, y + thick / 2, "done on a laptop", 11.5, 400, MUTED))
        parts.append(bar(y + thick + 2, deployed[stage], RUST))
        parts.append(text(across(deployed[stage]) + 6, y + thick + 2 + thick / 2, f"{deployed[stage]:.2f}" + (", the whole job" if stage == "all" else "")))
    parts.append(text((left + right) / 2, bottom + 36, "Board seconds for one second of sound", 12, 400, SOFT, "middle"))
    svg("time_by_stage.svg", 680, bottom + 52, "Where one second of sound goes on the board",
        "Bar chart. For each stage, two bars: the model as released and the model on the board now. Across: board seconds for one second of sound. "
        + " ".join(f"{name}: {released[stage]:.2f} as released, {deployed[stage]:.2f} now." if stage in released else f"{name}: done on a laptop as released, {deployed[stage]:.2f} now." for name, stage in rows), parts)
    print("as released:", {stage: round(value, 4) for stage, value in released.items()})
    print("on the board:", {stage: round(value, 4) for stage, value in deployed.items()})


def memory_map():
    """Four memories and what the main program keeps in each. Not to scale."""
    rows = list(csv.DictReader(open(DEPLOYED)))
    megabytes = lambda key: sum(float(row[f"memory_{key}_bytes"]) for row in rows) / len(rows) / 1e6
    model, sound, features, network, rest = megabytes("model"), megabytes("audio"), megabytes("features"), megabytes("network"), megabytes("scores") + megabytes("decoder")
    data = REPO / "models/distilled_every4/data.bin"
    assert struct.unpack("<I", data.read_bytes()[8:12])[0] == round(model * 1e6), "the results file is of another model"
    program = (REPO / "firmware/chordformer/build/chordformer.bin").stat().st_size
    parts = []

    def memory(y, name, detail):
        parts.append(text(40, y + 20, name, 13, 600))
        parts.append(text(40, y + 38, detail, 11.5, 400, SOFT))

    memory(18, "Internal flash", "128 KB")
    parts.extend(box(196, 18, 150, 56, "grey", ["Daisy bootloader", "starts the program"]))

    memory(98, "QSPI flash", "8 MB, slow to read")
    parts.extend(box(196, 98, 150, 56, "purple", ["The program", f"{program / 1000:.0f} KB at 0x90040000"]))
    parts.append(f'<rect x="360" y="90" width="280" height="72" rx="8" stroke-width="0.75" fill="#FFFFFF" stroke="#0F6E56" stroke-dasharray="4 3" />')
    parts.append(text(372, 102, f"data.bin, {data.stat().st_size / 1e6:.2f} MB at 0x90100000", 11.5, 600, "#085041"))
    parts.extend(box(370, 114, 118, 40, "model", ["the model", f"{model:.2f} MB"], sizes=(12, 11.5)))
    parts.extend(box(494, 114, 62, 40, "model", ["chords"], sizes=(12, 11.5)))
    parts.extend(box(562, 114, 70, 40, "model", ["test clip"], sizes=(12, 11.5)))

    memory(202, "SDRAM", "64 MB, outside the chip")
    held = [("model", "the model", model, 86), ("grey", "sound", sound, 70), ("grey", "features", features, 76), ("grey", "network", network, 76), ("grey", "scores, decoder", rest, 112)]
    x = 196
    for look, name, size, width in held:
        parts.extend(box(x, 202, width, 56, look, [name, f"{size:.2f} MB"], sizes=(12, 11.5)))
        x += width + 6
    parts.append(arrow([(429, 154), (429, 180), (239, 180), (239, 198)]))
    parts.append(text(334, 171, "copied when the board starts", 11.5, 400, SOFT, "middle"))
    parts.append(text(196, 272, f"{model + sound + features + network + rest:.1f} MB for one 80 s clip, as the board itself measured", 11.5, 400, SOFT))

    memory(300, "The chip's own RAM", "512 KB and 128 KB, fast")
    x = 196
    for name, more, width in [("attention", "one head's keys, values", 150), ("front end", "its tables", 110), ("the stack", "", 90)]:
        parts.extend(box(x, 300, width, 56, "grey", [name, more] if more else [name], sizes=(12, 11.5)))
        x += width + 6
    svg("memory_map.svg", 680, 374, "What sits in which of the board's memories",
        "Four memories. Internal flash, 128 KB: the Daisy bootloader. QSPI flash, 8 MB: the program and the data file, which holds the model, the chords and a test clip. "
        f"SDRAM, 64 MB: a copy of the model ({model:.2f} MB) and one clip's sound ({sound:.2f}), features ({features:.2f}), the network's working memory ({network:.2f}), and scores and decoder ({rest:.2f}). "
        "The chip's own RAM: one attention head's keys and values, the front end's tables and the stack.", parts)
    print(f"memory: model {model:.3f}  sound {sound:.3f}  features {features:.3f}  network {network:.3f}  scores and decoder {rest:.3f}  program {program} bytes  data file {data.stat().st_size} bytes")


if __name__ == "__main__":
    one_block()
    time_by_stage()
    memory_map()
