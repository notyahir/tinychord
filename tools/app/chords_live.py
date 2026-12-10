"""Chords, live, in the terminal: from the Daisy's own line input, worked out on the Daisy, or from the
laptop's microphone.

  ./chords --terminal --live                    the Daisy listens to its line input and names the chords
  ./chords --terminal --mic                     the Mac's default sound input, worked out on the laptop
  ./chords --terminal --mic --input Qu-6        an input whose name holds these words
  ./chords --terminal --mic --board             each window also goes to the Daisy, and its answer is shown
  ./chords --terminal --mic --replay song.wav   a file stands in for the microphone, at its own speed

Without --daisy, ffmpeg reads the input as mono sound at 22,050 samples a second, and about twice a second the
last window of it runs through the board's code (firmware/common) built for the laptop. The whole window is
decoded again every time, so a chord named a moment ago can still change. A page (http://127.0.0.1:8765)
shows the chord now, the input's loudness and the window as a strip of chords; the terminal shows one line
that keeps changing. Nothing is played and nothing is saved. Ctrl-C stops it. The first time, macOS asks
whether the terminal may use the microphone. Without that the input is silence, and the page says so.

Options:
  --daisy        what ./chords --terminal --live gives. The Daisy is sent "tinychord:live" and from then on
                 runs the last window of its line input again and again and prints that window's chords;
                 this program only shows them. A window of W seconds takes it about 0.3 W seconds. On
                 stopping, its last window of sound is fetched and checked on the laptop, frame by frame.
  --window S     the window: default 20 s, 10 with --board, 5 with --daisy
  --input WORDS  which sound input, by words of its name or by its number; --inputs lists them and stops
  --board        each window is also sent to the Daisy over USB; its chords appear a few seconds late
  --model NAME   default distilled_every4
  --shifts N, --replay FILE, --port N, --no-open, --windows N (stop after N windows)
"""
import argparse
import json
import os
import re
import select
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.dont_write_bytecode = True  # leave the thesis repo and the model folder untouched
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # tools/, for its other folders: -I leaves it off the path

import numpy as np

from board.board_check import (FRAMES_PER_SECOND, asked_for, audio_from_board, features_on_laptop, fingerprint, first_difference, from_frames, per_frame, read_answer,
                         run_on_board_patiently, run_on_laptop)
from app.chords_of import ATTENTION, POOL, board_with, network_bytes
from score.evaluate import ALL_BINS, HOP, REPO, SAMPLE_RATE, build_frontend, build_runner, data_of, frame_step, frames_in, read_lab

heard = np.zeros(0, dtype=np.int16)  # the sound so far, cut to the last minutes; the listening thread adds to it
arrived = 0  # samples heard since the start
lock = threading.Lock()
state = {"now": "", "rows": [], "window": 0.0, "level": 0.0, "took": 0.0, "note": "Waiting for sound.", "at": 0.0, "board": ""}

PAGE = """<!doctype html><meta charset="utf-8"><title>TinyChord, live</title>
<style>
body { font: 16px/1.4 -apple-system, "Helvetica Neue", Arial, sans-serif; color: #15181C; max-width: 1180px; margin: 32px auto; padding: 0 24px; }
h1 { font: 600 22px/1.2 Georgia, serif; margin: 0; }
p { margin: 4px 0; color: #3F4651; }
#now { font: 600 150px/1.1 Georgia, serif; margin: 24px 0 8px; min-height: 165px; }
#meter { height: 10px; background: #E6E9ED; margin: 6px 0 22px; } #level { height: 10px; width: 0; background: #1F5FA8; }
#strip { position: relative; height: 44px; border-left: 2px solid #15181C; border-right: 2px solid #B5471B; }
.box { position: absolute; top: 0; height: 44px; box-sizing: border-box; border: 1px solid #15181C; border-left-width: 2px; padding: 9px 6px; font-size: 17px; font-weight: 600; white-space: nowrap; overflow: hidden; background: #fff; }
.box.none { border-color: #AEB4BD; color: #5F6672; font-weight: 400; }
.box.last { background: #1F5FA8; color: #fff; }
#ends { display: flex; justify-content: space-between; color: #5F6672; font-size: 13px; margin-top: 4px; }
</style>
<h1>TinyChord, live</h1>
<p id="what"></p>
<div id="now"></div>
<div id="meter"><div id="level"></div></div>
<div id="strip"></div>
<div id="ends"><span id="from"></span><span id="to">now</span></div>
<p id="note"></p>
<script>
async function show() {
  try {
    const s = await (await fetch("/state")).json(), strip = document.getElementById("strip");
    document.getElementById("what").textContent = s.what;
    document.getElementById("now").textContent = s.now === "N" ? "no chord" : s.now;
    document.getElementById("now").style.color = s.now === "N" ? "#AEB4BD" : "#15181C";
    document.getElementById("level").style.width = Math.min(100, 100 * Math.sqrt(s.level)) + "%";
    document.getElementById("from").textContent = s.window ? Math.round(s.window) + " s ago" : "";
    document.getElementById("to").textContent = s.age > 1.5 ? s.age.toFixed(0) + " s ago" : "now";
    document.getElementById("note").textContent = [s.note, s.board, s.took ? "Each look at the window takes " + s.took.toFixed(2) + " s." : ""].filter(Boolean).join(" ");
    strip.innerHTML = "";
    s.rows.forEach(([start, end, name], k) => {
      const box = document.createElement("div");
      box.className = "box" + (name === "N" ? " none" : k === s.rows.length - 1 ? " last" : "");
      box.textContent = name; box.style.left = 100 * start / s.window + "%"; box.style.width = 100 * (end - start) / s.window + "%";
      strip.appendChild(box);
    });
  } catch (error) { document.getElementById("note").textContent = "The program has stopped. Run ./chords --terminal --mic again."; }
  setTimeout(show, 200);
}
show();
</script>
"""


# The sound inputs ffmpeg can open on this Mac, as (number, name).
def inputs():
    listing = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""], capture_output=True, text=True).stderr
    return [(int(number), name) for number, name in re.findall(r"\[(\d+)\] (.+)", listing.split("AVFoundation audio devices:")[-1])]


# Reads the sound as it comes and keeps its last three minutes. Runs in its own thread until ffmpeg ends.
def listen(process):
    global heard, arrived
    while True:
        piece = process.stdout.read(2 * 1024)
        if not piece: return
        samples = np.frombuffer(piece[:len(piece) // 2 * 2], dtype=np.int16)
        with lock:
            heard = np.concatenate([heard, samples])[-180 * SAMPLE_RATE:]
            arrived += len(samples)


# One chord name per frame for a stretch of sound, by the board's code on the laptop, and its spectrogram. `change`
# and `seventh` are the positions of the Daisy Pod's two knobs, -5 to 5 (firmware/common/chord_knobs.h): how readily
# the decoder changes the chord, and how readily it names a seventh. At 0 the chords are those of any clip.
def chords_in(samples, folder, runner, frontend, data, shifts, change=0, seventh=0):
    frames = len(samples) // HOP
    audio_file, feature_file, lab = Path(folder) / "window.s16", Path(folder) / "window.f32", Path(folder) / "window.lab"
    samples[:frames * HOP].tofile(audio_file)
    subprocess.run([frontend, str(audio_file), str(frames), str(feature_file)], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([runner, str(data), str(feature_file), str(frames), str(lab), "0", str(POOL), ATTENTION, str(shifts), "0", "clip", "-", str(change), str(seventh)], check=True,
                   stdout=subprocess.DEVNULL)
    return per_frame(read_lab(lab), frames), np.fromfile(feature_file, dtype=np.float32).reshape(-1, ALL_BINS)


# Serves the page from this program, on the first free port from the one asked for. Returns the server.
def serve(first_port, open_it):
    server = None
    for number in range(first_port, first_port + 10):
        try: server = ThreadingHTTPServer(("127.0.0.1", number), Handler); break
        except OSError: continue
    if server is None: sys.exit(f"ports {first_port} to {first_port + 9} are taken")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"The page is at {address}. Ctrl-C stops.", flush=True)
    if open_it: subprocess.run(["open", address])
    return server


# Live chords worked out on the Daisy from its own line input. Asks it to start, shows each window's answer as
# it comes, and on stopping fetches the last window's sound and checks the Daisy's answer on the laptop.
def daisy_live(args, data, port, window_s):
    step, frames = frame_step(data), frames_in(window_s)
    state["what"] = (f"The Daisy listens to its own line input and works out the chords itself. Model {args.model} ({network_bytes(data) / 1e6:.2f} MB), "
                     f"a window of {window_s:g} s.")
    print(state["what"])
    os.write(port, b"tinychord:live" + struct.pack("<II", frames, asked_for(POOL, ATTENTION, args.shifts, False, "board_read")))
    server = serve(args.port, not args.no_open)
    text, last, windows, stopping, ends, asked = b"", None, 0, False, [], []
    # Ctrl-C only asks: the Daisy is told to stop and its last window is read, so it is never left listening
    signal.signal(signal.SIGINT, lambda *_: asked.append(1))
    signal.signal(signal.SIGTERM, lambda *_: asked.append(1))
    try:
        while True:
            if select.select([port], [], [], 0.5)[0]:
                try: text += os.read(port, 65536)
                except BlockingIOError: pass
            if asked and not stopping:
                stopping = True
                os.write(port, b"tinychord:stop")
                print("\nStopping after the window the Daisy is working on.", flush=True)
            while b"clip done" in text:
                block, text = text.split(b"clip done", 1)
                lines = block.decode(errors="replace").splitlines()
                refused = [line for line in lines if line.startswith("clip refused")]
                if refused: sys.exit("the board says: " + refused[0])
                if any(line.startswith("live stopped") for line in lines) and not any(line.startswith("live window ends") for line in lines): raise StopIteration
                began = [line for line in lines if line.startswith("live window ends")]
                if not began: continue
                answer, words = read_answer(lines), began[0].split()
                took = [int(line.split()[3]) / 1000 for line in lines if line.startswith("live window took")][0]
                ends.append(int(words[5].rstrip(",")) / SAMPLE_RATE)
                last, windows = answer, windows + 1
                rows = [(start, end, label) for start, end, label in answer["chords"]]
                work = (answer.get("frontend_ms", 0) + answer.get("network_ms", 0) + answer.get("decoder_ms", 0)) / 1000
                level, quiet = float(words[-1]), any(line.startswith("live quiet") for line in lines)
                answer["quiet"] = quiet
                state.update(rows=rows, now=rows[-1][2], window=answer["frames"] / FRAMES_PER_SECOND, level=level, took=took, at=time.time() - took,
                             note="The Daisy hears silence: is something plugged into the Pod's line input, and playing?" if quiet else "",
                             board=f"The Daisy: {work:.2f} s of work for this window of {answer['frames'] / FRAMES_PER_SECOND:.0f} s.")
                recent = "  ".join(label for _, _, label in rows[-6:])
                print(f"\r  now: {state['now']:12s} level {level:5.3f}  {took:4.1f} s a window   lately: {recent[-60:]:60s}", end="", flush=True)
                if any(line.startswith("live stopped") for line in lines): raise StopIteration
                if args.windows and windows >= args.windows and not stopping:
                    stopping = True
                    os.write(port, b"tinychord:stop")
    except StopIteration: pass
    finally: server.shutdown()
    if last is None: sys.exit("\nThe Daisy gave no window.")

    # The check: the last window's sound, back from the Daisy, through the same code on the laptop
    heard = audio_from_board(port)
    count = len(heard) // HOP
    with tempfile.TemporaryDirectory() as folder:
        runner, frontend = build_runner(folder), build_frontend(folder)
        clip, _ = features_on_laptop(frontend, heard, folder, step)
        chords, _, _, prints = run_on_laptop(runner, data, clip, POOL, ATTENTION, folder, args.shifts)
    ours, theirs = per_frame(chords, count), per_frame(last["chords"], count)
    same = sum(a == b for a, b in zip(ours, theirs))
    if last["quiet"]: same, prints, last["prints"] = count, [], []  # a window the Daisy called silent was not run: only its sound and spectrogram compare
    intact = last["fingerprint"] == fingerprint(np.ascontiguousarray(clip[::step]).tobytes()) and last.get("audio_fingerprint") == fingerprint(heard.tobytes())
    hops = [b - a for a, b in zip(ends, ends[1:])]
    loud = 20 * np.log10(max(float(np.sqrt(np.mean((heard / 32768.0) ** 2))), 1e-9))
    print(f"\n{windows} windows." + (f" A new answer every {sum(hops) / len(hops):.2f} s of sound (from {min(hops):.2f} to {max(hops):.2f})." if hops else ""))
    if last["quiet"]: print(f"The last window was silence to the Daisy, so no chords to compare; its sound and spectrogram are {'bit for bit what the laptop computes' if intact else 'DIFFERENT'}. Its sound was at {loud:.1f} dB of full scale.")
    else: print(f"The last window, checked on the laptop: the same chord on {same} of {count} frames; sound and spectrogram {'bit for bit' if intact else 'DIFFERENT'}; "
                f"the numbers first differ {first_difference(prints, last['prints'])}. Its sound was at {loud:.1f} dB of full scale.")


# Serves the page, and under /state what it shows.
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/state": body, kind = json.dumps({**state, "age": time.time() - state["at"] if state["at"] else 0.0}).encode(), "application/json"
        else: body, kind = PAGE.encode(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *words): pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chords, live, from the laptop's microphone or another sound input.")
    parser.add_argument("--daisy", action="store_true")
    parser.add_argument("--windows", type=int, default=0)
    parser.add_argument("--input", default="default")
    parser.add_argument("--inputs", action="store_true")
    parser.add_argument("--window", type=float)
    parser.add_argument("--board", action="store_true")
    parser.add_argument("--model", default="distilled_every4")
    parser.add_argument("--shifts", type=int, default=1)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    # Ctrl-C and an ordinary kill both end the loop below, which stops ffmpeg and the page on its way out,
    # also when this was started in the background, where Ctrl-C's signal is otherwise ignored
    def stop(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    if args.inputs:
        for number, name in inputs(): print(f"  {number}  {name}")
        sys.exit()
    data = data_of("board" if args.model == "full" else f"board_{args.model}")
    if not data.exists(): sys.exit(f"{data.relative_to(REPO)} does not exist. The models are the folders of models/.")
    window_s = args.window or (5.0 if args.daisy else 10.0 if args.board else 20.0)
    port, why_not = board_with(data) if args.board or args.daisy else (None, None)
    if (args.board or args.daisy) and port is None: sys.exit(f"the board cannot be used: {why_not}")
    if args.daisy:
        daisy_live(args, data, port, window_s)
        sys.exit()

    # Step 1: which sound comes in: a file at its own speed, or a sound input by number or words of its name
    if args.replay:
        if not args.replay.exists(): sys.exit(f"{args.replay} does not exist")
        source, named = ["-re", "-i", str(args.replay)], f"{args.replay.name}, replayed"
    else:
        found = inputs()
        chosen = [(number, name) for number, name in found if args.input == str(number) or args.input.lower() in name.lower()]
        if args.input != "default" and len(chosen) != 1: sys.exit(f"--input {args.input} fits {len(chosen)} sound inputs. They are:\n" + "\n".join(f"  {number}  {name}" for number, name in found))
        source, named = ["-f", "avfoundation", "-i", f":{chosen[0][0] if chosen else 'default'}"], chosen[0][1] if chosen else "the default sound input"
    state["what"] = (f"Listening to {named}. Model {args.model} ({network_bytes(data) / 1e6:.2f} MB), the board's code on the laptop, a window of {window_s:g} s."
                     + (" Each window also goes to the board." if args.board else ""))

    with tempfile.TemporaryDirectory() as folder:
        runner, frontend = build_runner(folder), build_frontend(folder)
        errors = open(Path(folder) / "ffmpeg.txt", "w+")
        process = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-probesize", "32", "-analyzeduration", "0", *source, "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"],
                                   stdout=subprocess.PIPE, stderr=errors, stdin=subprocess.DEVNULL)
        threading.Thread(target=listen, args=(process,), daemon=True).start()

        # Step 2: the page, served from this program
        print(state["what"])
        server = serve(args.port, not args.no_open)

        # Step 3: again and again: the window that ends now, through the board's code, onto the page and the terminal
        try:
            silent_since, done = time.time(), 0
            while True:
                began = time.time()
                with lock: samples, count = heard[-int(window_s * SAMPLE_RATE):].copy(), arrived
                if process.poll() is not None and count == done:
                    errors.seek(0)
                    said = errors.read().strip()
                    if said: sys.exit("\nffmpeg stopped: " + said.splitlines()[-1] + "\nIf this is the microphone, allow it for this terminal in System Settings, Privacy & Security, Microphone.")
                    print("\nThe sound has ended.")
                    break
                if len(samples) < SAMPLE_RATE or count == done:
                    time.sleep(0.1)
                    continue
                done = count
                level = float(abs(samples[-SAMPLE_RATE // 2:].astype(np.int32)).max()) / 32768
                if level >= 0.003: silent_since = time.time()
                names, features = chords_in(samples, folder, runner, frontend, data, args.shifts)
                rows = from_frames(names, 0.0)
                update = {"rows": rows, "now": names[-1], "window": len(names) / FRAMES_PER_SECOND, "level": level, "at": time.time(),
                          "note": "The input is silent. If this is the microphone, macOS may be asking, or may have refused: System Settings, Privacy & Security, Microphone." if time.time() - silent_since > 4 else ""}

                # With --board the same window goes to the Daisy, and its answer is what is shown, late
                if port is not None:
                    frames = len(names)
                    port, answer, _, exchange_s = run_on_board_patiently(port, np.ascontiguousarray(features), POOL, ATTENTION, samples[:frames * HOP], args.shifts)
                    board = per_frame(answer["chords"], frames)
                    same, intact = sum(a == b for a, b in zip(names, board)), answer["fingerprint"] == fingerprint(np.ascontiguousarray(features).tobytes())
                    work = (answer["frontend_ms"] + answer["network_ms"] + answer["decoder_ms"]) / 1000
                    update.update(rows=from_frames(board, 0.0), now=board[-1],
                                  board=f"The board: the laptop's chord on {same} of {frames} frames, spectrogram {'bit for bit' if intact else 'DIFFERENT'}; {work:.1f} s of work for {frames / FRAMES_PER_SECOND:.0f} s of sound, {exchange_s:.1f} s with the sending.")
                update["took"] = time.time() - began
                state.update(update)
                recent = "  ".join(label for _, _, label in state["rows"][-6:])
                print(f"\r  now: {state['now']:12s} level {level:5.3f}   lately: {recent[-70:]:70s}", end="", flush=True)
                time.sleep(max(0.0, 0.5 - (time.time() - began)))
        except KeyboardInterrupt: print("\nStopped.")
        finally:
            process.terminate()
            server.shutdown()
