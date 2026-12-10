"""Name the chords in any audio file, or in what the board hears, and show them.

  ./chords --terminal            pick an audio file in a window
  ./chords --terminal song.wav   that file
  ./chords --live 20             the board records 20 s from its line input

A file is read at 22,050 samples a second in mono and cut into clips, as the board hears music one clip at a
time. Each clip goes through the board's three steps (front end, network, decoder) in the same C++
(firmware/common) built for the laptop. If the Daisy is plugged in, answers and holds the model named by
--model, each clip's sound is also sent to it over USB and the two answers are compared frame by frame: they
should be the same on every frame, with the board's spectrogram equal to the laptop's bit for bit. With --live
the board records from its line input and sends its recording back, and the laptop runs on that recording.

The chords are printed, one row per chord, and saved as a .lab file. A page that plays the sound with the
chords moving under it is written and opened in the browser. Nothing is played until you press play there.

Options:
  --model NAME            a folder of models/, default distilled_every4
  --clip-seconds S        default 80, the length the reported accuracy was measured with; up to 320 for a
                          model that reads every 4th frame
  --shifts N              default 1. With 3 the network also hears each clip a semitone lower and higher and
                          the answers are averaged: more accurate on jazz, three times the network's time.
  --tuning                the input follows each clip's tuning
  --start S, --seconds S  use only that stretch of the file; times stay the file's own
  --reference FILE.lab    the right chords (start, end and name on each line), to score the answer against
  --laptop, --no-open     do not use the board; do not open the page
  --out FOLDER            default eval/own/. It gets <name>.lab, .html, .board.lab (the board), .wav (--live).
"""
import argparse
import html
import json
import os
import select
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

sys.dont_write_bytecode = True  # leave the thesis repo and the model folder untouched
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # tools/, for its other folders: -I leaves it off the path

import numpy as np

from board.board_check import (FRAMES_PER_SECOND, MAX_KEYS, SHOWN, asked_for, audio_from_board, board_ports, check_room, exchange, fingerprint, from_frames, keys_needed, open_board,
                         per_frame, read_answer, run_on_board_patiently)
from score.evaluate import ALL_BINS, HOP, REPO, SAMPLE_RATE, board_audio, build_frontend, build_runner, data_of, frame_step, frames_in, read_lab, write_lab

POOL, ATTENTION = 4, "16"  # the setting every reported number uses: one attention key per 4 frames read (0.37 s of sound), and 16-bit attention


# The bytes of the weights in a model file. The file also holds the chord table and a test clip.
def network_bytes(data):
    with open(data, "rb") as file: header = file.read(24)
    return struct.unpack("<I", header[8:12])[0]


# The Adler-32 checksum of those bytes, which the board gives for the model it holds ("model adler32 ...").
def network_sum(data):
    whole = Path(data).read_bytes()
    start, count = struct.unpack("<II", whole[4:12])
    return zlib.adler32(whole[start:start + count])


# A time as minutes and seconds, such as 1:07.3.
def clock(seconds):
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


# What board_with says of a board that runs the streaming program (firmware/stream_live)
# instead of firmware/chordformer. That program holds a streaming model, which names the chords as the sound
# arrives, and it takes no clips.
STREAMING = "it runs the streaming program, which takes no clips"


# Whether the board's answer comes from the streaming program. Asked anything it does not take, such as how much
# memory it uses, it refuses: "clip refused: no model yet" before it has been sent its model, "clip refused: this
# program takes a model, audio, live and stop" after. The main program never says either.
def streaming_answer(lines):
    return any(line.startswith(("clip refused: no model yet", "clip refused: this program takes")) for line in lines)


# Opens the board if one is plugged in, answers within a few seconds, and holds this model: it is asked how
# much memory it uses, which takes under a second, and its first lines give its model's checksum and number of
# bytes. Returns the port and nothing, or no port and the reason in words. A board that runs the streaming
# program holds no model of this kind, and the answer is STREAMING: with its port only for a caller that asks with
# streaming=True and can use that program, and without for the others.
def board_with(data, streaming=False):
    if not board_ports(): return None, "no board is plugged in"
    # Another program that has the board's port open is reading what it prints: opening it here would take
    # lines away from that program, and a stop sent here would end its live chords. So the board is left to
    # it.
    holders = subprocess.run(["lsof", "-t", *board_ports()], capture_output=True, text=True).stdout.split()
    others = [pid for pid in holders if pid != str(os.getpid())]
    if others: return None, f"another TinyChord program is using the board (process {others[0]}; close that one first)"
    try:
        port = open_board()
        try: lines, _, _ = exchange(port, b"tinychord:memory", 8)
        except SystemExit:
            # It may still be in live chords from a cut-off run: tell it to stop, wait out its window, ask
            # again
            os.write(port, b"tinychord:stop")
            time.sleep(12)
            while select.select([port], [], [], 0.5)[0]: os.read(port, 65536)
            lines, _, _ = exchange(port, b"tinychord:memory", 8)
    except (SystemExit, OSError): return None, "the board does not answer (is it running firmware/chordformer?)"
    if streaming_answer(lines):
        if streaming: return port, STREAMING
        os.close(port)  # left open, the port would keep every other TinyChord program away from the board (see above)
        return None, STREAMING
    held = [int(line.split()[2]) for line in lines if line.startswith("memory model ")]
    # Two models can have the same number of bytes (models/full and models/distilled_every4 do), so the board
    # also gives the checksum of its model. A program that gives none is taken at its number of bytes.
    sums = [int(line.split()[2], 16) for line in lines if line.startswith("model adler32 ")]
    other = (f"({held[0] / 1e6:.2f} MB, not {network_bytes(data) / 1e6:.2f})" if held and held[0] != network_bytes(data) else
             "of the same size" if sums and sums[0] != network_sum(data) else None)
    if other:
        os.close(port)  # left open, the port would keep every other TinyChord program away from the board (see above)
        return None, f"the board holds another model {other}"
    return port, None


# Asks for an audio file in a window (macOS). Returns its path, or stops if none was picked.
def picked_file():
    asked = subprocess.run(["osascript", "-e", 'POSIX path of (choose file with prompt "Pick an audio file for TinyChord" of type {"public.audio"})'], capture_output=True, text=True)
    if asked.returncode != 0 or not asked.stdout.strip(): sys.exit("no file picked. Give one as ./chords --terminal song.wav, or use ./chords --live 20 for the board's input.")
    return Path(asked.stdout.strip())


# The page that plays the file with its chords under it: one strip of boxes for each answer, in lines of 20 s,
# the chord sounding now marked, and a click on a box moves the sound there. Plain HTML with one small script,
# no network.
def page(title, audio_path, strips, facts):
    return f"""<!doctype html><meta charset="utf-8"><title>{html.escape(title)}: chords</title>
<style>
body {{ font: 16px/1.4 -apple-system, "Helvetica Neue", Arial, sans-serif; color: #15181C; max-width: 1180px; margin: 32px auto; padding: 0 24px; }}
h1 {{ font: 600 26px/1.2 Georgia, serif; margin: 0 0 4px; }}
p {{ margin: 4px 0; color: #3F4651; }}
audio {{ width: 100%; margin: 16px 0 8px; }}
#now {{ font: 600 40px/1.2 Georgia, serif; margin: 8px 0 20px; min-height: 48px; }}
.line {{ position: relative; margin: 0 0 16px 76px; }}
.line > .at {{ font-size: 13px; color: #5F6672; font-variant-numeric: tabular-nums; margin-bottom: 2px; }}
.strip {{ position: relative; height: 30px; margin-bottom: 3px; }}
.strip > .who {{ position: absolute; left: -76px; top: 6px; width: 66px; text-align: right; font-size: 12px; color: #5F6672; }}
.box {{ position: absolute; top: 0; height: 28px; box-sizing: border-box; border: 1px solid #15181C; border-left-width: 2px; padding: 3px 5px; font-size: 14px; font-weight: 600; white-space: nowrap; overflow: hidden; cursor: pointer; background: #fff; }}
.s1 .box {{ background: #E6E9ED; }} .s2 .box {{ background: #F3E2DA; }}
.box.none {{ border-color: #AEB4BD; color: #5F6672; font-weight: 400; }}
.box.on {{ background: #1F5FA8; color: #fff; }}
.cursor {{ position: absolute; top: 18px; bottom: -3px; width: 2px; background: #B5471B; display: none; }}
</style>
<h1>{html.escape(title)}</h1>
{"".join(f"<p>{html.escape(fact)}</p>" for fact in facts)}
<audio id="sound" controls src="{audio_path.resolve().as_uri()}"></audio>
<div id="now"></div>
<div id="lines"></div>
<script>
const strips = {json.dumps(strips)}, perLine = 20, sound = document.getElementById("sound"), lines = document.getElementById("lines");
const length = Math.max(...strips.map(s => s.rows[s.rows.length - 1][1]));
const boxes = strips.map(() => []), cursors = [];
for (let first = 0; first < length; first += perLine) {{
  const line = document.createElement("div"); line.className = "line";
  line.innerHTML = `<div class="at">${{Math.floor(first / 60)}}:${{String(Math.floor(first % 60)).padStart(2, "0")}}</div>`;
  strips.forEach((strip, k) => {{
    const row = document.createElement("div"); row.className = "strip s" + k;
    row.innerHTML = `<div class="who">${{strip.name}}</div>`;
    for (const [start, end, name] of strip.rows) {{
      if (end <= first || start >= first + perLine) continue;
      const from = Math.max(start, first), to = Math.min(end, first + perLine), box = document.createElement("div");
      box.className = "box" + (name === "N" ? " none" : ""); box.textContent = name; box.title = name;
      box.style.left = (from - first) / perLine * 100 + "%"; box.style.width = (to - from) / perLine * 100 + "%";
      box.onclick = () => {{ sound.currentTime = start; }};
      row.appendChild(box); boxes[k].push([from, to, box]);
    }}
    line.appendChild(row);
  }});
  const cursor = document.createElement("div"); cursor.className = "cursor"; line.appendChild(cursor); cursors.push(cursor);
  lines.appendChild(line);
}}
function show() {{
  const t = sound.currentTime;
  boxes.forEach(list => list.forEach(([from, to, box]) => box.classList.toggle("on", t >= from && t < to)));
  cursors.forEach((cursor, k) => {{ const inside = t >= k * perLine && t < (k + 1) * perLine; cursor.style.display = inside ? "block" : "none"; if (inside) cursor.style.left = (t - k * perLine) / perLine * 100 + "%"; }});
  const row = strips[0].rows.find(([start, end]) => t >= start && t < end);
  document.getElementById("now").textContent = row ? row[2] : "";
  requestAnimationFrame(show);
}}
show();
</script>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Name the chords in an audio file, or in what the board hears with --live.")
    parser.add_argument("audio", type=Path, nargs="?")
    parser.add_argument("--live", type=float, nargs="?", const=20.0, metavar="SECONDS")
    parser.add_argument("--laptop", action="store_true")
    parser.add_argument("--board", action="store_true", help="not needed: the board is used whenever it answers")
    parser.add_argument("--model", default="distilled_every4")
    parser.add_argument("--clip-seconds", type=float, default=80.0)
    parser.add_argument("--shifts", type=int, default=1)
    parser.add_argument("--tuning", action="store_true")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--out", type=Path, default=REPO / "eval/own")
    args = parser.parse_args()
    data = data_of("board" if args.model == "full" else f"board_{args.model}")
    if not data.exists(): sys.exit(f"{data.relative_to(REPO)} does not exist. The models are the folders of models/.")
    step = frame_step(data)
    args.out.mkdir(parents=True, exist_ok=True)
    port, why_not = (None, "--laptop was given") if args.laptop else board_with(data)
    board, board_ms, intact = None, 0.0, True

    if args.live is not None:
        # Step 1, live: the board records from its line input, names the chords, and sends its recording back
        if port is None: sys.exit(f"--live needs the board: {why_not}")
        clip_frames = total = frames_in(args.live)
        check_room(clip_frames, step)
        print(f"The board records for {args.live:g} s now, with its LED on. Sound goes into the Pod's line input.", flush=True)
        lines, _, _ = exchange(port, b"tinychord:record" + struct.pack("<II", total, asked_for(POOL, ATTENTION, args.shifts, args.tuning)), patience=4 * args.live + 120)
        answer = read_answer(lines)
        samples = audio_from_board(port)
        if len(samples) != total * HOP or fingerprint(samples.tobytes()) != answer["audio_fingerprint"]: sys.exit("the board's recording changed on its way back")
        loudest = float(abs(samples.astype(np.int32)).max()) / 32768
        print(f"Recorded. Loudest sample {loudest:.3f} of 1." + (" That is silence: is something plugged into the line input, and playing?" if loudest < 0.01 else ""))
        import soundfile
        name = "live_" + time.strftime("%Y-%m-%d_%H%M%S")
        sound = args.out / f"{name}.wav"
        soundfile.write(sound, samples, SAMPLE_RATE, subtype="PCM_16")
        board, board_ms = per_frame(answer["chords"], total), answer["frontend_ms"] + answer["network_ms"] + answer["decoder_ms"]
        title, args.start = f"What the board heard, {time.strftime('%H:%M:%S')}", 0.0
    else:
        # Step 1, a file: the sound as the board gets it: mono, 22,050 samples a second, 16-bit, whole frames
        sound = args.audio or picked_file()
        if not sound.exists(): sys.exit(f"{sound} does not exist")
        clip_frames = frames_in(args.clip_seconds)
        check_room(clip_frames, step)
        if keys_needed(clip_frames, step, POOL) > MAX_KEYS: sys.exit(f"clips of {args.clip_seconds:g} s need more attention keys than the board has room for ({MAX_KEYS})")
        import librosa
        music, _ = librosa.load(str(sound), sr=SAMPLE_RATE, mono=True, offset=args.start, duration=args.seconds)
        if len(music) < HOP: sys.exit("less than one frame of sound in that stretch of the file")
        total = 1 + len(music) // HOP  # frames, counted as the dataset evaluation counts them
        samples, name, title = board_audio(music, total), sound.stem, sound.name
    seconds = total / FRAMES_PER_SECOND
    print(f"{title}: {clock(seconds)} of sound. Model {args.model} ({network_bytes(data) / 1e6:.2f} MB). " + ("The board is used too." if port is not None else f"Laptop only: {why_not}."), flush=True)

    with tempfile.TemporaryDirectory() as folder:
        # Step 2: the laptop, with the board's code: the front end on each clip by itself, then the network
        # and the decoder, each clip decoded by itself as the board decodes
        runner, frontend = build_runner(folder), build_frontend(folder)
        audio_file, feature_file, lab = Path(folder) / "audio.s16", Path(folder) / "features.f32", Path(folder) / "laptop.lab"
        samples.tofile(audio_file)
        began = time.monotonic()
        subprocess.run([frontend, str(audio_file), str(clip_frames), str(feature_file)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([runner, str(data), str(feature_file), str(clip_frames), str(lab), "0", str(POOL), ATTENTION, str(args.shifts), "1" if args.tuning else "0", "clip"], check=True, stdout=subprocess.DEVNULL)
        laptop_s = time.monotonic() - began
        laptop = per_frame(read_lab(lab), total)
        features = np.fromfile(feature_file, dtype=np.float32).reshape(-1, ALL_BINS)

        # Step 3: the answer, as one row per chord, in the file's own time
        rows = from_frames(laptop, args.start)
        print(f"\nChords (start, end, name), from the board's code on the laptop in {laptop_s:.1f} s:")
        for start, end, label in rows: print(f"  {clock(start):>8s} {clock(end):>8s}  {label}")
        print(flush=True)

        # Step 4: the board, one clip at a time: it gets the clip's sound and does the whole job itself. A
        # live recording is already its answer, and only its spectrogram is compared.
        if args.live is not None: intact = answer["fingerprint"] == fingerprint(np.ascontiguousarray(features[:total]).tobytes())
        elif port is not None:
            board = []
            for first in range(0, total, clip_frames):
                frames = min(clip_frames, total - first)
                print(f"The board takes the clip at {clock(args.start + first / FRAMES_PER_SECOND)}: {frames / FRAMES_PER_SECOND:.0f} s of sound, about {0.4 * frames / FRAMES_PER_SECOND * args.shifts:.0f} s of work.", flush=True)
                clip = np.ascontiguousarray(features[first:first + frames])
                port, answer, _, _ = run_on_board_patiently(port, clip, POOL, ATTENTION, samples[first * HOP:(first + frames) * HOP], args.shifts, args.tuning)
                board += per_frame(answer["chords"], frames)
                board_ms += answer["frontend_ms"] + answer["network_ms"] + answer["decoder_ms"]
                intact = intact and answer["fingerprint"] == fingerprint(clip.tobytes())

    # Step 5: the files, and the board's answer beside the laptop's
    write_lab(rows, args.out / f"{name}.lab")
    facts = [f"Model {args.model}, clips of {seconds if args.live is not None else args.clip_seconds:g} s" + (f", {args.shifts} shifts" if args.shifts > 1 else "") + ". Click a chord to hear it from there."]
    strips = [{"name": "laptop", "rows": rows}]
    if board is not None:
        same = sum(a == b for a, b in zip(laptop, board))
        write_lab(from_frames(board, args.start), args.out / f"{name}.board.lab")
        print(f"The board: the same chord as the laptop on {same} of {total} frames; its front end gave {'the same spectrogram, bit for bit' if intact else 'a DIFFERENT spectrogram'}.")
        print(f"It took {board_ms / 1000:.1f} s for {seconds:.1f} s of sound: {board_ms / 1000 / seconds:.2f} s per second of audio, sound to chords.")
        facts.append(f"The board gave the same chord as the laptop on {same} of {total} frames, in {board_ms / 1000 / seconds:.2f} s per second of audio.")
        if same == total: strips = [{"name": "board", "rows": rows}]
        else: strips.append({"name": "board", "rows": from_frames(board, args.start)})

    # Step 6: the score against the right chords, if they were given
    try:
        if args.reference: from scorer import score  # the thesis repository's, needed only here
    except ModuleNotFoundError:
        print("\nNot scored: --reference needs the scorer of the thesis repository (TINYCHORD_THESIS in docs/setup.md).")
        args.reference = None
    if args.reference:
        reference = [(max(start, args.start), min(end, args.start + seconds), label) for start, end, label in read_lab(args.reference) if end > args.start and start < args.start + seconds]
        if not reference: sys.exit(f"{args.reference} has no chords in that stretch of the file")
        print(f"\nScored against {args.reference.name}, percent of the time judged ({', '.join(SHOWN)}):")
        for machine, names in [("laptop", laptop)] + ([("board", board)] if board is not None else []):
            result = score(reference, from_frames(names, args.start))
            print(f"  {machine:8s}" + "".join(f"{100 * result.get(rule, float('nan')):8.1f}" for rule in SHOWN))
            if machine == "laptop": facts.append("Against the reference: " + ", ".join(f"{rule} {100 * result.get(rule, float('nan')):.1f}" for rule in SHOWN) + ".")
        strips.append({"name": "reference", "rows": reference})

    # Step 7: write and open the page that plays the sound with the chords under it. Nothing plays by itself.
    shown = lambda path: path.relative_to(REPO) if path.is_relative_to(REPO) else path
    (args.out / f"{name}.html").write_text(page(title, sound, strips, facts))
    print(f"\nSaved {shown(args.out / f'{name}.lab')}. The page with the sound and the chords: {shown(args.out / f'{name}.html')}")
    if not args.no_open: subprocess.run(["open", str(args.out / f"{name}.html")])
