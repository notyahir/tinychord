"""TinyChord's app, in the browser: live chords and recordings. ./chords opens it.

  ./chords                  the app
  ./chords --live           the app, with the Daisy already listening to its line input
  ./chords --mic            the app, with the laptop's sound input already running
  ./chords --mic --stream   the same, named by the streaming model on the laptop
  ./chords song.wav         the app, with that recording's chords worked out

This file serves the two pages in tools/app/page/ and answers their requests under /api/: index.html, a text
screen with four screens (Live, Recording, System, Tools), and classic.html. tools/app/README.md describes
them and their files. It listens on this computer only (127.0.0.1). Nothing is played unless you press play.

Live. "Daisy" sends the board one message and from then on only shows what it prints: the board listens to
its own line input and names the chords of window after window by itself (RunLive in firmware/chordformer).
"This laptop" reads a sound input through ffmpeg and runs the board's code, built for the laptop, on the last
window about twice a second. A chord is settled once it has passed the middle of a window; the next window
may still change what is newer. Stopping the Daisy fetches its last window's sound and runs it on the laptop
as a check. A laptop session can be kept as a recording.
The decoder's two settings that the Daisy Pod has knobs for (`knobs`: how readily the chord changes, how readily a
seventh is named) act on a laptop session's windows, from the next window on. /api/live/knobs sets them, and
/api/live says where they stand. A Daisy that names the chords reads its own two knobs for each window and
says where they stand (`pod` in /api/live): the app's two are not sent to it. Files and streaming use neither.
If the Daisy runs the streaming program instead (firmware/stream_live), board_with
(chords_of.py) tells so from its answer, and the app only reads its lines: a chord each time the one shown changes,
final when it comes, a step every 92.9 ms, and once a second the time, the steps, the input's loudest sample and any
sound lost. A board that was reset is sent its model first (models/stream_0.17_8bit). With --stream, or "stream" in
the request that starts it, a laptop session runs that same chain on the laptop in place of windows
(tools/laptop/stream_laptop.cpp, built on first use), and is read the same way.

Recording. An audio file is cut into clips and run through the board's code on the laptop and, if the Daisy
is plugged in and holds the model, on the Daisy too, clip by clip, as tools/app/chords_of.py does. A Daisy that runs
the streaming program takes no clips, so the file is then worked out on the laptop only. Each result is kept in
eval/own/<id>/ (result.json, chords.lab, and the audio if it was dropped onto the page).

Models and programs. The app works with one model at a time, --model at the start. The page can choose another
folder of models/; if the Daisy holds a different model, or runs the streaming program, the chosen one is sent first
with the main program, by tools/flash.sh (send_model). /api/program puts either program on the Daisy
(put_streaming): "streaming" flashes firmware/stream_live and sends it its model, "main" flashes firmware/chordformer
with the app's model.

Options: --live, --mic, --stream, --file FILE (with --reference FILE.lab to score it), --model NAME (default
distilled_every4), --port N, --no-open.
"""
import argparse
import json
import os
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.dont_write_bytecode = True  # leave the thesis repo and the model folder untouched
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # tools/, for its other folders: -I leaves it off the path

import numpy as np

from board.board_check import (FRAMES_PER_SECOND, MAX_KEYS, SHOWN, asked_for, audio_from_board, check_room, exchange, features_on_laptop, fingerprint, first_difference, from_frames,
                         keys_needed, per_frame, read_answer, run_on_board_patiently, run_on_laptop)
from app.chords_live import chords_in, inputs
from app.chords_of import ATTENTION, POOL, STREAMING, board_with, network_bytes
from score.evaluate import ALL_BINS, HOP, REPO, SAMPLE_RATE, board_audio, build_frontend, build_runner, data_of, frame_step, frames_in, read_lab, write_lab

HERE = Path(__file__).absolute().parent / "page"
OWN = REPO / "eval/own"
STREAM_MODEL = REPO / "models/stream_0.17_8bit/data.bin"  # the streaming model: what the streaming program is sent after a reset
STREAM_PROGRAM = REPO / "firmware/stream_live"  # the streaming program, flashed by put_streaming
STREAM_LAPTOP = REPO / "tools/laptop/stream_laptop.cpp"  # its live chain, built for the laptop by built_stream
STREAM_KEYS, STREAM_COST = 54, 15.0  # as the streaming program is built (its Makefile), so that the laptop names the chords the board would
STEP = 4 * HOP / SAMPLE_RATE  # s of sound in one step of the streaming chain: it reads every 4th frame
KINDS = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".ogg": "audio/ogg", ".aiff": "audio/aiff", ".aif": "audio/aiff"}

board_lock = threading.Lock()  # one thing talks to the Daisy at a time
programs = {}  # the laptop programs, built once: "runner" and "frontend", and "stream" if the laptop streams
jobs = {}  # recordings being worked on or just finished, by id
deploy = {"running": False}  # the model being sent to the Daisy, or what came of the last one
settings = argparse.Namespace()
# The positions of the Daisy Pod's two knobs, -5 to 5, for the windows of a laptop session: how readily the decoder
# changes the chord, and how readily it names a seventh (firmware/common/chord_knobs.h). 0 is what every clip has.
knobs = {"change": 0, "seventh": 0}
on_board = {"streaming": False}  # whether the Daisy runs the streaming program, as last seen


# The folder the laptop programs are built in, made on first use and removed when the app closes.
def scratch():
    if "folder" not in programs: programs["folder"] = tempfile.mkdtemp(prefix="tinychord_app_")
    return programs["folder"]


# The laptop builds of the board's code, made on first use and kept while the app runs.
def built():
    if "runner" not in programs:
        programs["runner"], programs["frontend"] = build_runner(scratch()), build_frontend(scratch())
    return programs["runner"], programs["frontend"]


# The streaming program's live chain built for the laptop (tools/laptop/stream_laptop.cpp, on the board's code in
# firmware/common), made on first use and kept while the app runs.
def built_stream():
    if "stream" not in programs:
        for needed in (STREAM_LAPTOP, STREAM_MODEL):
            if not needed.exists(): raise SystemExit(f"This laptop cannot stream: {needed} is not here.")
        program = Path(scratch()) / "stream_laptop"
        made = subprocess.run(["c++", "-std=c++14", "-O2", "-ffp-contract=off", "-I", str(REPO / "firmware/common"), "-o", str(program), str(STREAM_LAPTOP)], capture_output=True, text=True)
        if made.returncode != 0: raise SystemExit("stream_laptop did not build: " + made.stderr.strip()[-400:])
        programs["stream"] = program
    return programs["stream"]


# The model file (data.bin) in models/<name>.
def model_data(name):
    return data_of("board" if name == "full" else f"board_{name}")


# Keeps what an answer of board_with says of the program the Daisy runs, and passes the answer on. An answer that
# says nothing of it (the board is busy with another program, or does not answer) leaves what was seen before, so
# that the page can still name the board's model while a live session holds the port.
def seen(port, why):
    if port is not None or why == STREAMING or why.startswith(("the board holds another", "no board")): on_board["streaming"] = why == STREAMING
    return port, why


# Whether the Daisy is there and holds the model, asked afresh unless it is busy. The port is closed again.
# A Daisy that runs the streaming program is there too: it is "connected", with "streaming" set.
def board_status():
    if not board_lock.acquire(blocking=False): return {"connected": True, "busy": True, "why": "the Daisy Pod is in use", "streaming": on_board["streaming"]}
    try:
        port, why = seen(*board_with(model_data(settings.model)))
        if port is not None: os.close(port)
        there = port is not None or why == STREAMING
        return {"connected": there, "busy": False, "why": "" if there else why, "streaming": on_board["streaming"]}
    finally: board_lock.release()


# ------------------------------------------------------------------------------------------------------------
# Live


class Live:
    """One live session. `rows` is what has been settled, `tail` what the newest window still shows after it.
    A streaming session (`streaming`) has steps in place of windows: its `tail` is the chord shown now, since `since`."""
    streaming = False

    def __init__(self, source, window, where):
        self.source, self.window, self.where = source, window, where
        self.rows, self.tail, self.settled = [], [], 0.0
        self.shown, self.since, self.loud = None, 0.0, 0.0
        self.level, self.took, self.heard, self.at = 0.0, 0.0, 0.0, 0.0
        self.note, self.check, self.error, self.work = "", None, "", 0.0
        self.pod = None  # what a Daisy Pod that names the chords says of its two knobs: their positions, or why it does not read them
        self.running, self.asked_stop, self.windows, self.saved = True, False, 0, None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    # A new window's chords, in session time. What lies before the middle of the window is settled now.
    def take(self, rows, start, end):
        until = max(self.settled, (start + end) / 2)
        for begin, finish, label in rows:
            begin, finish = max(begin, self.settled), min(finish, until)
            if finish - begin < 1e-6: continue
            if self.rows and self.rows[-1][2] == label and abs(self.rows[-1][1] - begin) < 1e-3: self.rows[-1] = (self.rows[-1][0], finish, label)
            else: self.rows.append((begin, finish, label))
        self.settled = until
        self.tail = [(max(begin, until), finish, label) for begin, finish, label in rows if finish > until + 1e-6]
        self.heard, self.at, self.windows = end, time.time(), self.windows + 1

    # What the page is told about the session.
    def state(self):
        now = self.tail[-1][2] if self.tail else self.rows[-1][2] if self.rows else ""
        return {"running": self.running, "source": self.source, "where": self.where, "window": self.window, "rows": self.rows[-400:], "tail": self.tail, "now": now,
                "settled": self.settled, "heard": self.heard, "level": self.level, "took": self.took, "work": self.work, "age": time.time() - self.at if self.at else 0.0,
                "windows": self.windows, "note": self.note, "check": self.check, "error": self.error, "saved": self.saved, "streaming": self.streaming, "pod": self.pod}

    # One line of a streaming run, from the streaming program on the board or from stream_laptop on this laptop, which
    # print alike: "chord <s> <name>" each time the chord shown changes, final when it comes, and once a second "live
    # <s> s: <n> steps, loudest <x>, waiting <w> of <room>, lost <k>". `who` runs it, and `silence` is the note for an
    # input that has been silent for more than 4 s, as a windowed laptop session waits before it says so. Returns
    # whether the run has ended ("clip done").
    def stream_line(self, line, who, silence):
        if line.startswith("chord "):
            _, at, label = line.split(maxsplit=2)
            at = float(at)
            if self.shown is not None and at > self.since: self.rows.append((self.since, at, self.shown))
            self.shown, self.since = label, at
            self.heard, self.settled, self.windows = max(self.heard, at), at, max(self.windows, 1)
        elif status := re.match(r"live\s+([\d.]+) s: (\d+) steps, loudest\s+([\d.]+), waiting \d+ of \d+, lost (\d+)$", line):  # the board prints a space where a minus sign would go
            self.heard, self.windows, self.level, lost = float(status[1]), max(int(status[2]), 1), float(status[3]), int(status[4])
            if self.level >= 0.003: self.loud = self.heard
            self.note = f"{who} lost sound: it fell behind." if lost else silence if self.heard - self.loud > 4 else ""
        elif line.startswith("step: mean"):
            self.work = int(line.split()[2]) / 1e6
        elif stopped := re.match(r"live stopped after (\d+) steps", line):
            # The run's end: its last step ran (4 n - 2) hops in, as the step for frame read k runs 2 frames after
            # it. The time heard reaches that, so that the chord shown last, which may have come after the last line
            # of the second, keeps its row.
            steps = int(stopped[1])
            if steps: self.heard, self.windows = max(self.heard, (4 * steps - 2) * HOP / SAMPLE_RATE), max(self.windows, steps)
        elif line.startswith("clip refused"):
            raise SystemExit(f"{who} says: {line}")
        elif line == "clip done":
            if self.shown is not None and self.heard > self.since: self.rows.append((self.since, self.heard, self.shown))
            self.tail = []
            return True
        self.tail = [(self.since, self.heard, self.shown)] if self.shown is not None else []
        self.at = time.time()
        return False

    # Asks the session to stop and waits for it, a minute at most.
    def stop(self):
        self.asked_stop = True
        self.thread.join(timeout=60)

    # The session's thread: listens until the session ends, and keeps the reason if it failed.
    def run(self):
        try: self.listen()
        except SystemExit as stopped: self.error = str(stopped) or "stopped"
        except Exception as wrong: self.error = f"{type(wrong).__name__}: {wrong}"
        self.running = False


class DaisyLive(Live):
    """The Daisy listens to its own line input and names the chords itself; this only reads what it prints.
    Its two knobs set the decoder for each window, and it says their positions with the window (`pod`)."""

    def listen(self):
        data = model_data(settings.model)
        step, frames = frame_step(data), frames_in(self.window)
        with board_lock:
            port, why = seen(*board_with(data, streaming=True))
            if port is None: raise SystemExit(f"The Daisy Pod cannot be used: {why}.")
            try:
                if why == STREAMING: return self.listen_stream(port)
                os.write(port, b"tinychord:live" + struct.pack("<II", frames, asked_for(POOL, ATTENTION, 1, False, "board_read")))
                text, last, stopping = b"", None, False
                while True:
                    if select.select([port], [], [], 0.3)[0]:
                        try: text += os.read(port, 65536)
                        except BlockingIOError: pass
                    if self.asked_stop and not stopping:
                        stopping = True
                        os.write(port, b"tinychord:stop")
                    ended = False
                    while b"clip done" in text:
                        block, text = text.split(b"clip done", 1)
                        lines = block.decode(errors="replace").splitlines()
                        refused = [line for line in lines if line.startswith("clip refused")]
                        if refused: raise SystemExit("The Daisy Pod says: " + refused[0])
                        if any(line.startswith("knobs not read") for line in lines): self.pod = {"why": "no screen"}
                        began = [line for line in lines if line.startswith("live window ends")]
                        if began:
                            answer, words = read_answer(lines), began[0].split()
                            answer["knobs"] = turned = next(((int(line.split()[2]), int(line.split()[4])) for line in lines if line.startswith("knobs change")), None)
                            if turned: self.pod = {"change": turned[0], "seventh": turned[1]}
                            elif self.pod is None: self.pod = {"why": "older program"}  # a program from before it read them for the laptop
                            answer["quiet"] = any(line.startswith("live quiet") for line in lines)
                            end, length = int(words[5].rstrip(",")) / SAMPLE_RATE, answer["frames"] / FRAMES_PER_SECOND
                            self.level = float(words[-1])
                            self.took = [int(line.split()[3]) / 1000 for line in lines if line.startswith("live window took")][0]
                            self.work = (answer.get("frontend_ms", 0) + answer.get("network_ms", 0) + answer.get("decoder_ms", 0)) / 1000
                            self.note = "The Daisy Pod hears silence. Is something plugged into its line input, and playing?" if answer["quiet"] else ""
                            self.take([(end - length + a, end - length + b, label) for a, b, label in answer["chords"]], end - length, end)
                            last = answer
                        if any(line.startswith("live stopped") for line in lines): ended = True
                    if ended: break

                # The check: the last window's sound, back from the Daisy, through the same code on the laptop
                if last is not None:
                    heard = audio_from_board(port)
                    count = len(heard) // HOP
                    runner, frontend = built()
                    with tempfile.TemporaryDirectory() as folder:
                        clip, _ = features_on_laptop(frontend, heard, folder, step)
                        chords, _, _, prints = run_on_laptop(runner, data, clip, POOL, ATTENTION, folder, 1, False, *(last["knobs"] or (0, 0)))
                    intact = last["fingerprint"] == fingerprint(np.ascontiguousarray(clip[::step]).tobytes()) and last.get("audio_fingerprint") == fingerprint(heard.tobytes())
                    same = count if last["quiet"] else sum(a == b for a, b in zip(per_frame(chords, count), per_frame(last["chords"], count)))
                    self.check = {"same": same, "frames": count, "intact": intact, "quiet": last["quiet"], "differ": "nowhere" if last["quiet"] else first_difference(prints, last["prints"])}
            finally: os.close(port)


    # The board runs the streaming program instead (firmware/stream_live): a step
    # every 92.9 ms, each frame read through the network once, and a line each time the chord shown changes, which is
    # final when it comes (stream_line reads them). Its model lives in the board's SDRAM, so after a reset it is sent
    # again first (stream_model_onto).
    def listen_stream(self, port):
        self.streaming = True
        stream_model_onto(port, exchange(port, b"tinychord:stop", 8)[0])
        self.where, self.window, self.took = "the Daisy Pod's line input, streaming", STEP, STEP
        os.write(port, b"tinychord:live" + struct.pack("<II", 1, 1))  # the board's inbox drops a message of 0 frames; the window is not used
        text, stopping = b"", False
        while True:
            if select.select([port], [], [], 0.2)[0]:
                try: text += os.read(port, 65536)
                except BlockingIOError: pass
            if self.asked_stop and not stopping:
                stopping = True
                os.write(port, b"tinychord:stop")
            *complete, text = text.split(b"\n")
            for line in (raw.decode(errors="replace").strip() for raw in complete):
                if self.stream_line(line, "The Daisy Pod", "The Daisy Pod hears silence. Is something plugged into its line input, and playing?"): return


# Sends the streaming program its model (STREAM_MODEL) if it has none: the model lives in the board's SDRAM, which a
# reset empties. `lines` is the program's last answer, which says "no model yet" then. Returns what the program
# said of the model it loaded ("model <n> bytes, adler32 <x>", "test clip <n> frames, fingerprint <x>"), or nothing
# if it had one already.
def stream_model_onto(port, lines):
    if not any("no model yet" in line for line in lines): return []
    if not STREAM_MODEL.exists(): raise SystemExit(f"The Daisy Pod runs the streaming program but has no model, and {STREAM_MODEL} is not here.")
    data = STREAM_MODEL.read_bytes()
    lines, _, _ = exchange(port, b"tinychord:data" + struct.pack("<II", len(data), zlib.adler32(data)) + data, 60)
    if "data done" not in lines: raise SystemExit("The Daisy Pod refused the streaming model: " + " ".join(lines[-2:]))
    return [line.strip() for line in lines if line.startswith(("model ", "test clip "))]


SILENT = "The input is silent. If this is the microphone, macOS may be asking, or may have refused: System Settings, Privacy & Security, Microphone."


class LaptopLive(Live):
    """A sound input of this laptop (or a file standing in for one), through the board's code on the laptop."""

    def __init__(self, source, window, where, command):
        self.command, self.sound, self.count = command, np.zeros(0, dtype=np.int16), 0
        self.turned = set()  # the positions of the two knobs that its windows were decoded with
        self.lock = threading.Lock()  # sound and count change together: whoever reads both holds this
        super().__init__(source, window, where)

    # Reads the sound as it comes and keeps its last twenty minutes. Runs in its own thread until ffmpeg ends. A
    # streaming session also passes each piece on, as it came, to `onward` (the streaming chain's input), and closes
    # that at the end, which ends the chain.
    def hear(self, process, onward=None):
        try:
            while True:
                piece = process.stdout.read(2 * 1024)
                if not piece: return
                with self.lock:
                    self.sound = np.concatenate([self.sound, np.frombuffer(piece[:len(piece) // 2 * 2], dtype=np.int16)])[-20 * 60 * SAMPLE_RATE:]
                    self.count += len(piece) // 2
                if onward is not None:
                    onward.write(piece)
                    onward.flush()
        except (BrokenPipeError, ValueError): pass  # the chain ended first
        finally:
            if onward is not None:
                try: onward.close()
                except OSError: pass

    def listen(self):
        data, (runner, frontend) = model_data(settings.model), built()
        self.count, done, silent_since = 0, 0, time.time()
        with tempfile.TemporaryDirectory() as folder:
            errors = open(Path(folder) / "ffmpeg.txt", "w+")
            process = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-probesize", "32", "-analyzeduration", "0", *self.command, "-ac", "1", "-ar", str(SAMPLE_RATE),
                                        "-f", "s16le", "-"], stdout=subprocess.PIPE, stderr=errors, stdin=subprocess.DEVNULL)
            threading.Thread(target=self.hear, args=(process,), daemon=True).start()
            try:
                while not self.asked_stop:
                    began = time.time()
                    with self.lock: sound, count = self.sound, self.count
                    if process.poll() is not None and count == done:
                        errors.seek(0)
                        said = errors.read().strip()
                        if said: raise SystemExit("ffmpeg stopped: " + said.splitlines()[-1] + " If this is the microphone, allow it for the terminal in System Settings, Privacy & Security, Microphone.")
                        break
                    samples = sound[-int(self.window * SAMPLE_RATE):]
                    if len(samples) < SAMPLE_RATE or count == done:
                        time.sleep(0.1)
                        continue
                    done = count
                    self.level = float(abs(samples[-SAMPLE_RATE // 2:].astype(np.int32)).max()) / 32768
                    if self.level >= 0.003: silent_since = time.time()
                    self.note = SILENT if time.time() - silent_since > 4 else ""
                    turned = (knobs["change"], knobs["seventh"])
                    self.turned.add(turned)
                    names, _ = chords_in(samples, folder, runner, frontend, data, 1, *turned)
                    end, length = count / SAMPLE_RATE, len(names) / FRAMES_PER_SECOND
                    self.take([(end - length + a, end - length + b, label) for a, b, label in from_frames(names, 0.0)], end - length, end)
                    self.took = self.work = time.time() - began
                    time.sleep(max(0.0, 0.4 - (time.time() - began)))
            finally: process.terminate()
        self.settle_all()

    # At the end nothing more will come, so what the last window showed stands.
    def settle_all(self):
        for begin, finish, label in self.tail:
            if self.rows and self.rows[-1][2] == label and abs(self.rows[-1][1] - begin) < 1e-3: self.rows[-1] = (self.rows[-1][0], finish, label)
            else: self.rows.append((begin, finish, label))
        self.tail, self.settled = [], self.heard

    # Keeps the session as a recording: its sound and the chords as they were named live.
    def keep(self):
        import soundfile
        if self.running or not self.rows or len(self.sound) < SAMPLE_RATE: return None
        name = "Live session, " + time.strftime("%d %b %Y, %H:%M")
        folder = OWN / slug("live")
        folder.mkdir(parents=True, exist_ok=True)
        with self.lock: sound, count = self.sound, self.count
        first = count - len(sound)  # the session's sample that the kept sound starts with: not 0 once twenty minutes have passed
        heard = sound[:max(min(int(self.heard * SAMPLE_RATE), count) - first, 0)]  # up to the end of the last window that was named
        if not len(heard): return None
        offset = first / SAMPLE_RATE  # a session longer than what is kept loses its start
        rows = [(max(a - offset, 0.0), b - offset, label) for a, b, label in self.rows if b - offset > 0]
        soundfile.write(folder / "audio.wav", heard, SAMPLE_RATE, subtype="PCM_16")
        write_lab(rows, folder / "chords.lab")
        model, data = (STREAM_MODEL.parent.name, STREAM_MODEL) if self.streaming else (settings.model, model_data(settings.model))
        how = (f"a step every {STEP * 1000:.1f} ms, by the streaming program's code on the laptop" if self.streaming else
               f"in windows of {self.window:g} s, by the Daisy Pod's code on the laptop")
        result = {"id": folder.name, "name": name, "created": time.time(), "seconds": len(heard) / SAMPLE_RATE, "model": model, "model_mb": network_bytes(data) / 1e6,
                  "clip_seconds": self.window, "shifts": 1, "rows": rows, "laptop_seconds": None, "board": None, "reference": None, "audio": str(folder / "audio.wav"),
                  "live": f"Named live from {self.where}, {how}.{self.turned_how()}", "knobs": sorted(self.turned), **peaks_of(heard)}
        (folder / "result.json").write_text(json.dumps(result))
        self.saved = folder.name
        return folder.name

    # What a kept session says of the two knobs: nothing if every window had them at 0. Its "knobs" are the positions
    # its windows had, each as [change, seventh].
    def turned_how(self):
        if self.turned <= {(0, 0)}: return ""
        if len(self.turned) > 1: return " The decoder's two settings, chord changes and sevenths, were moved during it."
        (change, seventh), = self.turned
        return f" The decoder's two settings were at {change:+d} for chord changes and {seventh:+d} for sevenths, of -5 to +5."


class LaptopStream(LaptopLive):
    """A sound input of this laptop, or a file standing in for one, through the streaming model on the laptop: the live
    chain the streaming program runs on the board, one sample at a time (stream_laptop), which prints what the board
    prints. A step every 92.9 ms, and each chord final when it comes. The sound is kept, as in a laptop session."""
    streaming = True

    def listen(self):
        program = built_stream()
        self.count, last, self.took = 0, "", STEP  # an answer every step, as the Daisy's streaming session says
        with tempfile.TemporaryDirectory() as folder:
            errors = open(Path(folder) / "ffmpeg.txt", "w+")
            process = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-probesize", "32", "-analyzeduration", "0", *self.command, "-ac", "1", "-ar", str(SAMPLE_RATE),
                                        "-f", "s16le", "-"], stdout=subprocess.PIPE, stderr=errors, stdin=subprocess.DEVNULL)
            chain = subprocess.Popen([str(program), str(STREAM_MODEL), str(STREAM_KEYS), str(STREAM_COST), "60"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            threading.Thread(target=self.hear, args=(process, chain.stdin), daemon=True).start()
            text, stopping, ended = b"", False, False
            try:
                while not ended:
                    if self.asked_stop and not stopping:
                        stopping = True
                        process.terminate()  # the chain then takes what it was sent, says how it went, and ends
                    if not select.select([chain.stdout], [], [], 0.2)[0]: continue
                    piece = os.read(chain.stdout.fileno(), 65536)
                    if not piece: break
                    *complete, text = (text + piece).split(b"\n")
                    for line in (raw.decode(errors="replace").strip() for raw in complete):
                        last = line or last
                        ended = ended or self.stream_line(line, "This laptop", SILENT)
            finally:
                process.terminate()
                if chain.poll() is None:
                    try: chain.wait(timeout=10)
                    except subprocess.TimeoutExpired: chain.kill()
            errors.seek(0)
            said = errors.read().strip()
            if said and not stopping: raise SystemExit("ffmpeg stopped: " + said.splitlines()[-1] + " If this is the microphone, allow it for the terminal in System Settings, Privacy & Security, Microphone.")
            if not ended: raise SystemExit(f"stream_laptop stopped before the end of the sound. Its last words: {last}")


live = None


# Starts the live session the page asked for: the Daisy, a file replayed, or one of the laptop's sound inputs. A
# laptop session streams if it asks to ("stream": true), or by default with --stream. The Daisy streams when it runs
# the streaming program, whatever was asked.
def start_live(asked):
    global live
    if live is not None and live.running: return {"error": "A live session is already running."}
    if deploy["running"]: return {"error": "A model is being sent to the Daisy Pod. Wait until it is done."}
    stream = asked.get("source") != "daisy" and bool(asked.get("stream", settings.stream))
    if stream and not stream_state()["laptop"]: return {"error": f"This laptop cannot stream: it needs {STREAM_LAPTOP} and {STREAM_MODEL}."}
    window = STEP if stream else float(asked.get("window") or (5 if asked.get("source") == "daisy" else 20))
    laptop, how = (LaptopStream, ", streaming") if stream else (LaptopLive, "")
    if asked.get("source") == "daisy":
        live = DaisyLive("daisy", window, "the Daisy Pod's line input")
    elif asked.get("source") == "replay":
        path = Path(asked.get("path", ""))
        if not path.exists(): return {"error": f"{path} does not exist."}
        live = laptop("replay", window, f"{path.name}, replayed{how}", ["-re", "-i", str(path)])
    else:
        found = inputs()
        chosen = [(number, name) for number, name in found if str(asked.get("input")) == str(number)]
        live = laptop("laptop", window, (chosen[0][1] if chosen else "the default sound input") + how, ["-f", "avfoundation", "-i", f":{chosen[0][0] if chosen else 'default'}"])
    return {"started": True}


# ------------------------------------------------------------------------------------------------------------
# Recordings


# A folder name for a recording: its name in plain characters, then the date and time.
def slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()[:60] + time.strftime("_%Y%m%d-%H%M%S")


# The waveform as the page draws it: the loudest sample of every 50 ms, in thousandths of full scale.
def peaks_of(samples):
    step = SAMPLE_RATE // 20
    count = len(samples) // step
    loud = abs(samples[:count * step].astype(np.int32)).reshape(count, step).max(axis=1) if count else np.zeros(0)
    return {"peaks": [int(round(1000 * value / 32768)) for value in loud], "peak_seconds": step / SAMPLE_RATE}


# Works out one recording's chords, on the laptop and, if asked and possible, on the Daisy. Runs in its own
# thread and leaves its progress and then its result in jobs[id].
def analyze(job):
    try:
        import librosa
        data = model_data(job["model"])
        step, clip_frames = frame_step(data), frames_in(job["clip_seconds"])
        check_room(clip_frames, step)
        if keys_needed(clip_frames, step, POOL) > MAX_KEYS: raise SystemExit(f"Clips of {job['clip_seconds']:g} s need more attention keys than the Daisy Pod has room for.")
        job["stage"] = "Reading the sound"
        try: music, _ = librosa.load(job["audio"], sr=SAMPLE_RATE, mono=True)
        except Exception as wrong: raise SystemExit(f"{job['name']} could not be read as sound ({type(wrong).__name__}: {wrong}).".replace(": )", ")"))  # librosa's own words are often empty
        if len(music) < HOP: raise SystemExit("There is less than one frame of sound in that file.")
        total = 1 + len(music) // HOP
        samples, seconds = board_audio(music, total), total / FRAMES_PER_SECOND
        runner, frontend = built()
        folder = Path(job["folder"])
        with tempfile.TemporaryDirectory() as work:
            job["stage"] = "The Daisy Pod's code on the laptop"
            audio_file, feature_file, lab = Path(work) / "audio.s16", Path(work) / "features.f32", Path(work) / "laptop.lab"
            samples.tofile(audio_file)
            began = time.monotonic()
            subprocess.run([frontend, str(audio_file), str(clip_frames), str(feature_file)], check=True, stdout=subprocess.DEVNULL)
            subprocess.run([runner, str(data), str(feature_file), str(clip_frames), str(lab), "0", str(POOL), ATTENTION, str(job["shifts"]), "0", "clip"], check=True, stdout=subprocess.DEVNULL)
            laptop_s = time.monotonic() - began
            laptop = per_frame(read_lab(lab), total)
            features = np.fromfile(feature_file, dtype=np.float32).reshape(-1, ALL_BINS)
        rows = from_frames(laptop, 0.0)
        result = {"id": job["id"], "name": job["name"], "created": time.time(), "seconds": seconds, "model": job["model"], "model_mb": network_bytes(data) / 1e6,
                  "clip_seconds": job["clip_seconds"], "shifts": job["shifts"], "rows": rows, "laptop_seconds": laptop_s, "board": None, "reference": None, "audio": job["audio"],
                  **peaks_of(samples)}
        job["partial"] = result  # the page can show the laptop's answer while the Daisy works

        board = None
        if job["board"]:
            with board_lock:
                port, why = seen(*board_with(data))
                if port is None: result["board"] = {"used": False, "why": why}
                else:
                    try:
                        board, board_ms, intact, clips = [], 0.0, True, -(-total // clip_frames)
                        for number, first in enumerate(range(0, total, clip_frames)):
                            frames = min(clip_frames, total - first)
                            job["stage"] = f"The Daisy Pod: clip {number + 1} of {clips}, {frames / FRAMES_PER_SECOND:.0f} s"
                            clip = np.ascontiguousarray(features[first:first + frames])
                            port, answer, _, _ = run_on_board_patiently(port, clip, POOL, ATTENTION, samples[first * HOP:(first + frames) * HOP], job["shifts"], False)
                            board += per_frame(answer["chords"], frames)
                            board_ms += answer["frontend_ms"] + answer["network_ms"] + answer["decoder_ms"]
                            intact = intact and answer["fingerprint"] == fingerprint(clip.tobytes())
                            job["progress"] = (number + 1) / clips
                        same = sum(a == b for a, b in zip(laptop, board))
                        result["board"] = {"used": True, "same": same, "frames": total, "intact": intact, "seconds": board_ms / 1000, "rtf": board_ms / 1000 / seconds,
                                           "rows": None if same == total else from_frames(board, 0.0)}
                        write_lab(from_frames(board, 0.0), folder / "board.lab")
                    finally: os.close(port)

        # The chords are saved before anything is scored: scoring needs the thesis repo's scorer and a reference
        # it can read, and a failure there must not lose the answer.
        write_lab(rows, folder / "chords.lab")
        if job.get("reference"):
            try:
                from scorer import score  # the thesis repo's, needed only here
                reference = [(start, min(end, seconds), label) for start, end, label in read_lab(job["reference"]) if start < seconds]
                scores = {"laptop": score(reference, rows)}
                if board is not None: scores["board"] = score(reference, from_frames(board, 0.0))
                result["reference"] = {"name": job["reference_name"], "rows": reference, "rules": SHOWN,
                                       "scores": {machine: {rule: 100 * found.get(rule, float("nan")) for rule in SHOWN} for machine, found in scores.items()}}
            except ModuleNotFoundError: result["reference_error"] = "Not scored: that needs the scorer of the thesis repository (TINYCHORD_THESIS in docs/setup.md)."
            except (Exception, SystemExit) as wrong: result["reference_error"] = f"Not scored: {type(wrong).__name__}: {wrong}"
        (folder / "result.json").write_text(json.dumps(result))
        job.update(stage="Done", done=True, result=result)
    except SystemExit as stopped: job.update(error=str(stopped) or "stopped", done=True)
    except Exception as wrong: job.update(error=f"{type(wrong).__name__}: {wrong}", done=True)


# Starts working out a recording's chords in a thread of its own. Returns the job's id.
def start_job(name, audio, folder, board=True, shifts=1, clip_seconds=80.0, reference=None, reference_name=None):
    job = {"id": folder.name, "name": name, "audio": str(audio), "folder": str(folder), "board": board, "shifts": shifts, "clip_seconds": clip_seconds, "model": settings.model,
           "reference": reference, "reference_name": reference_name, "stage": "Starting", "progress": 0.0, "done": False}
    jobs[job["id"]] = job
    threading.Thread(target=analyze, args=(job,), daemon=True).start()
    return job["id"]


# The recordings kept in eval/own, newest first, as the page lists them.
def recordings():
    found = []
    for path in OWN.glob("*/result.json"):
        try: result = json.loads(path.read_text())
        except (OSError, ValueError): continue
        found.append({key: result.get(key) for key in ("id", "name", "created", "seconds", "model")} | {"board": bool(result.get("board") and result["board"].get("used")),
                                                                                                      "reference": bool(result.get("reference")), "live": bool(result.get("live"))})
    return sorted(found, key=lambda item: -(item["created"] or 0))


# ------------------------------------------------------------------------------------------------------------
# Models


# The models that can be chosen: the folders of models/ with a data.bin, and how many MB of each model file
# are the weights. One made with linear attention is left out: the board's program was not built for it.
def models():
    # Not a streaming model: it runs only in the streaming program, which gets it over USB (stream_model_onto), and
    # in stream_laptop
    return [{"name": path.parent.name, "mb": network_bytes(path) / 1e6} for path in sorted((REPO / "models").glob("*/data.bin"))
            if "linattn" not in path.parent.name and not (path.parent / "stream.json").exists()]


# Whether a Daisy sits in its bootloader, waiting for a program. It has no serial port then, but dfu-util sees
# it, at the address tools/flash.sh looks for.
def waiting_for_flash():
    try: found = subprocess.run(["dfu-util", "-l"], capture_output=True, text=True).stdout
    except FileNotFoundError: return False
    return any("Found DFU" in line and "0x90040000" in line for line in found.splitlines())


# What the page is told about the model being sent.
def deploy_state():
    return {key: deploy.get(key) for key in ("running", "name", "stage", "progress", "result", "failed")}


# Runs tools/flash.sh as it is run by hand. For the main program with a model file: DATA=models/<name>/data.bin
# tools/flash.sh chordformer 30. That sends the model if the board does not have this file, flashes the program
# again, and listens for 30 s while the board checks itself against PyTorch's answer for the test clip inside the
# model file. For the streaming program: tools/flash.sh stream_live 8, with no model file, as that program takes its
# model over USB once it runs. Leaves its progress in `deploy` and returns what the script said, and its last lines.
# The script gets a process group of its own, so that Ctrl-C in the app's terminal does not cut a transfer:
# a cut one leaves half a model on the board. It does not get a session of its own: started that way it is
# killed by a hang-up signal the moment the board leaves its port to restart.
def flash(program, data=None, seconds=30):
    environment = dict(os.environ, DATA=str(data.resolve())) if data is not None else {name: value for name, value in os.environ.items() if name != "DATA"}
    script = subprocess.Popen([str(REPO / "tools/flash.sh"), program, str(seconds)], env=environment, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, preexec_fn=os.setpgrp)
    deploy["script"], text, lines = script, "", []
    while True:
        piece = os.read(script.stdout.fileno(), 4096)
        if not piece: break
        text += piece.decode(errors="replace")
        lines = [part.strip() for part in re.split(r"[\r\n]+", text[-2000:]) if part.strip()]
        if not lines: continue
        percent = re.search(r"(\d+)%", lines[-1])
        deploy["sent"] = deploy["sent"] or lines[-1].startswith("Wrote sector")  # tools/board/dfu_send.py, a line for each sector it has written
        deploy["progress"] = int(percent.group(1)) / 100 if percent else None
        deploy["stage"] = (("Flashed. The Daisy Pod is starting and checking itself" if data is not None else "Flashed. The Daisy Pod is starting") if f"Flashed {program}." in text else
                           re.sub(r"\s+", " ", re.sub(r"\[[= ]*\]", " ", lines[-1]))[:160])
    code = script.wait()
    return text, f"tools/flash.sh ended with {f'signal {-code}' if code < 0 else f'code {code}'}. Its last words: " + " / ".join(lines[-3:]) + "."


# Whether a send to the Daisy may flash it: not while another program holds its port, and not when none is
# plugged in, unless one waits in its bootloader with no program running (a send that was cut leaves it so). A
# board that does not answer is flashed: tools/flash.sh asks it to enter flash mode, and else asks for its buttons.
def may_flash(why):
    return not why.startswith("another") and not (why.startswith("no board") and not waiting_for_flash())


# Makes `name` the app's model. If a Daisy is plugged in and does not hold it, or runs the streaming program, the model
# is sent first with the main program (flash above). Runs in its own thread (deploying) and leaves its progress and
# then its result in `deploy`.
def send_model(name):
    data, began = model_data(name), time.time()
    with board_lock:
        deploy["stage"] = "Asking the Daisy Pod what it holds"
        port, why = seen(*board_with(data))
        if port is not None:
            os.close(port)
            settings.model = name
            deploy["result"] = f"The Daisy Pod already holds {name}. Nothing was sent."
        elif not may_flash(why):  # this laptop can still use the model
            settings.model = name
            deploy["result"] = f"The app uses {name} now, on this laptop. Nothing was sent to the Daisy Pod: {why}."
        else:
            text, ended = flash("chordformer", data)
            if "Flashed chordformer." not in text: raise SystemExit(ended)
            deploy["stage"] = "Asking the Daisy Pod what it holds now"
            port, after = seen(*board_with(data))
            if port is None: raise SystemExit(f"The model was sent, but the Daisy Pod does not show it: {after}.")
            os.close(port)
            settings.model = name
            check = [line.strip() for line in text.splitlines() if line.startswith("chords against PyTorch")]
            deploy["result"] = (("The Daisy Pod ran the streaming program, and runs the main program again. " if why == STREAMING else "")
                                + f"The Daisy Pod holds {name}. Sending and checking took {(time.time() - began) / 60:.1f} minutes. "
                                + (f"The Daisy Pod's own check, {check[-1]}." if check else "The Daisy Pod printed no check of itself in 30 s."))


# Puts the streaming program on the Daisy (firmware/stream_live), then sends it its model, which it
# keeps in SDRAM. A Daisy that runs it already is only sent its model, if it has none. Runs in its own thread
# (deploying) and leaves its progress and then its result in `deploy`.
def put_streaming():
    began = time.time()
    with board_lock:
        deploy["stage"] = "Asking the Daisy Pod what it runs"
        port, why = seen(*board_with(model_data(settings.model), streaming=True))
        if why != STREAMING:
            if port is not None: os.close(port)  # the main program, with the app's model: there is no reason then
            elif not may_flash(why): raise SystemExit(f"The streaming program was not put on the Daisy Pod: {why}.")
            text, ended = flash("stream_live", seconds=8)
            if "Flashed stream_live." not in text: raise SystemExit(ended)
            deploy["stage"] = "Sending the streaming model"
            port, after = seen(*board_with(model_data(settings.model), streaming=True))
            if after != STREAMING:
                if port is not None: os.close(port)
                raise SystemExit(f"The streaming program was flashed, but the Daisy Pod does not answer as it: {after or 'it answers as the main program'}.")
        try: loaded = stream_model_onto(port, exchange(port, b"tinychord:stop", 8)[0])
        finally: os.close(port)
        said = f" It says: {'; '.join(loaded)}." if loaded else ""
        deploy["result"] = (f"The Daisy Pod already runs the streaming program{', and was sent its model' if loaded else ', with its model'}.{said}" if why == STREAMING else
                            f"The Daisy Pod runs the streaming program, with {STREAM_MODEL.parent.name}. Flashing and sending took {(time.time() - began) / 60:.1f} minutes.{said}")


# Runs one send to the Daisy (send_model or put_streaming) and keeps how it ended in `deploy`.
def deploying(work, *given):
    try: work(*given)
    except SystemExit as stopped: deploy["failed"] = str(stopped) + (" The Daisy Pod may be left without a whole model or program: send a model again before using it." if deploy["sent"] else "")
    except Exception as wrong: deploy["failed"] = f"{type(wrong).__name__}: {wrong}"
    deploy.update(running=False, stage="", progress=None, script=None)


# Starts a send to the Daisy in a thread of its own, unless a send, a live session or a recording is under way.
# `name` is what the page shows as being sent.
def start_deploy(name, work, *given):
    if deploy["running"]: return {"error": "A model is already being sent."}
    if live is not None and live.running: return {"error": "Stop listening first."}
    if any(not job["done"] for job in jobs.values()): return {"error": "A recording is being worked on. Wait until it is done."}
    deploy.clear()
    deploy.update(running=True, name=name, stage="Starting", progress=None, result=None, failed=None, sent=False, script=None)
    threading.Thread(target=deploying, args=(work, *given), daemon=True).start()
    return {"started": True}


# Makes `name` the app's model, sending it to the Daisy if need be (send_model).
def start_model(name):
    if name not in [model["name"] for model in models()]: return {"error": f"There is no model {name} that can be sent."}
    return start_deploy(name, send_model, name)


# Puts a program on the Daisy: "streaming" (put_streaming), or "main", firmware/chordformer with the app's model
# (send_model, which flashes only a Daisy that does not run it with that model).
def start_program(program):
    if program == "main": return start_deploy(settings.model, send_model, settings.model)
    if program != "streaming": return {"error": f"There is no program {program}: the programs are streaming and main."}
    if not stream_state()["board"]: return {"error": f"The streaming program cannot be put on the Daisy Pod from here: it needs {STREAM_PROGRAM} and {STREAM_MODEL}."}
    return start_deploy("the streaming program", put_streaming)


# What the page is told of streaming: the streaming model, whether this laptop can stream (laptop), whether the
# streaming program can be put on the Daisy (board), and whether laptop sessions stream unless asked (default, --stream).
def stream_state():
    have = STREAM_MODEL.exists()
    return {"model": STREAM_MODEL.parent.name, "model_mb": network_bytes(STREAM_MODEL) / 1e6 if have else None, "laptop": have and STREAM_LAPTOP.exists(),
            "board": have and (STREAM_PROGRAM / "Makefile").exists(), "default": bool(settings.stream)}


# ------------------------------------------------------------------------------------------------------------
# The server


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # Sends an answer: a dict or a list as JSON, bytes as they are.
    def send(self, body, kind="application/json", status=200, extra=()):
        if isinstance(body, (dict, list)): body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in extra: self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    # A file, whole or the part a Range header asks for: a browser needs parts to move about in a sound file.
    def send_file(self, path, download=None):
        size, asked = path.stat().st_size, re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        first, last = 0, size - 1
        if asked and (asked.group(1) or asked.group(2)):
            if asked.group(1): first, last = int(asked.group(1)), min(int(asked.group(2)) if asked.group(2) else size - 1, size - 1)
            else: first = max(size - int(asked.group(2)), 0)
        self.send_response(206 if asked else 200)
        self.send_header("Content-Type", KINDS.get(path.suffix.lower(), "application/octet-stream"))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(last - first + 1))
        if asked: self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        if download: self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        with open(path, "rb") as file:
            file.seek(first)
            left = last - first + 1
            while left > 0:
                piece = file.read(min(left, 1 << 16))
                if not piece: break
                try: self.wfile.write(piece)
                except (BrokenPipeError, ConnectionResetError): return
                left -= len(piece)

    # The bytes that came with a request.
    def body(self):
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    # What the pages read: the state under /api/, a recording's sound or chords, and the pages' own files.
    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        asked = dict(urllib.parse.parse_qsl(url.query))
        if url.path == "/api/status":
            # "model" is the app's own, for windows of sound and for files, whatever session runs. board "model" is the
            # one the Daisy runs, and "stream" what streaming there is (stream_state), with the streaming model. Which
            # of them names the chords of a session is that session's "streaming" (/api/live).
            data, board, stream = model_data(settings.model), board_status(), stream_state()
            board["model"] = (stream["model"] if board["streaming"] else settings.model) if board["connected"] else None
            board["model_mb"] = (stream["model_mb"] if board["streaming"] else network_bytes(data) / 1e6) if board["connected"] else None
            return self.send({"model": settings.model, "model_mb": network_bytes(data) / 1e6,
                              "step": frame_step(data), "board": board, "stream": stream, "inputs": inputs(), "start": settings.start})
        if url.path == "/api/live": return self.send((live.state() if live is not None else {"running": False, "rows": [], "tail": [], "now": ""}) | knobs)
        if url.path == "/api/recordings": return self.send(recordings())
        if url.path == "/api/models": return self.send({"models": models(), "deploy": deploy_state()})
        if url.path == "/api/deploy": return self.send(deploy_state())
        if url.path == "/api/job":
            job = jobs.get(asked.get("id"))
            if job is None: return self.send({"error": "No such recording is being worked on."}, status=404)
            return self.send({key: job.get(key) for key in ("id", "stage", "progress", "done", "error", "result", "partial")})
        if url.path == "/api/recording":
            path = OWN / Path(asked.get("id", "")).name / "result.json"
            return self.send(path.read_bytes()) if path.exists() else self.send({"error": "No such recording."}, status=404)
        if url.path in ("/audio", "/lab"):
            folder = OWN / Path(asked.get("id", "")).name
            if not (folder / "result.json").exists(): return self.send({"error": "No such recording."}, status=404)
            result = json.loads((folder / "result.json").read_text())
            if url.path == "/lab":
                which = "board.lab" if asked.get("which") == "board" and (folder / "board.lab").exists() else "chords.lab"
                return self.send_file(folder / which, download=f"{Path(result['name']).stem}.{'board.' if which == 'board.lab' else ''}lab")
            audio = Path(result["audio"])
            return self.send_file(audio) if audio.exists() else self.send({"error": "The sound file is no longer where it was."}, status=404)
        name = "index.html" if url.path == "/" else url.path.lstrip("/")
        path = HERE / Path(name).name
        if path.suffix in (".html", ".css", ".js") and path.exists(): return self.send(path.read_bytes(), KINDS[path.suffix])
        self.send({"error": "Not found."}, status=404)

    # What the pages ask to be done: live sessions, models, uploads, runs and deletions.
    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        asked = dict(urllib.parse.parse_qsl(url.query))
        sent = self.body()  # always read: bytes left unread would be taken for the start of the next request on this connection
        if url.path == "/api/live/start": return self.send(start_live(json.loads(sent or b"{}")))
        if url.path == "/api/live/stop":
            if live is not None: live.stop()
            return self.send(live.state() if live is not None else {"running": False})
        if url.path == "/api/live/keep":
            kept = live.keep() if isinstance(live, LaptopLive) else None
            return self.send({"id": kept} if kept else {"error": "There is no finished laptop session to keep."})
        if url.path == "/api/live/knobs":  # {"change": n} or {"seventh": n}, or both: a laptop session's next window has them
            for name, position in json.loads(sent or b"{}").items():
                if name in knobs: knobs[name] = max(-5, min(5, int(position)))
            return self.send(knobs)
        if url.path == "/api/model": return self.send(start_model(json.loads(sent or b"{}").get("name", "")))
        if url.path == "/api/program": return self.send(start_program(json.loads(sent or b"{}").get("program", "")))
        if url.path == "/api/upload":  # the sound of a file dropped onto the page; a reference's chords may follow
            name = Path(asked.get("name", "recording.wav")).name
            folder = OWN / slug(Path(name).stem)
            folder.mkdir(parents=True, exist_ok=True)
            audio = folder / ("audio" + Path(name).suffix.lower())
            audio.write_bytes(sent)
            return self.send({"id": folder.name, "name": name})
        if url.path == "/api/reference":
            name = Path(asked.get("id", "")).name  # empty for a missing id, and OWN itself is not a recording
            folder = OWN / name
            if not name or not folder.is_dir(): return self.send({"error": "No such recording."}, status=404)
            (folder / "reference.lab").write_bytes(sent)
            return self.send({"ok": True})
        if url.path == "/api/run":
            given = json.loads(sent or b"{}")
            if any(not job["done"] for job in jobs.values()): return self.send({"error": "Another recording is being worked on."})
            if deploy["running"]: return self.send({"error": "A model is being sent to the Daisy Pod. Wait until it is done."})
            if given.get("path"):  # a file named by where it is on this computer
                audio = Path(given["path"]).expanduser()
                if not audio.exists(): return self.send({"error": f"{audio} does not exist."})
                folder, name = OWN / slug(audio.stem), audio.name
                folder.mkdir(parents=True, exist_ok=True)
            else:
                folder = OWN / Path(given.get("id", "")).name
                found = sorted(folder.glob("audio.*")) if folder.exists() else []
                if not found: return self.send({"error": "No such recording."}, status=404)
                audio, name = found[0], given.get("name") or found[0].name
            reference = folder / "reference.lab"
            if given.get("reference_path") and Path(given["reference_path"]).expanduser().exists(): shutil.copy(Path(given["reference_path"]).expanduser(), reference)
            return self.send({"id": start_job(name, audio, folder, bool(given.get("board", True)), int(given.get("shifts", 1)), float(given.get("clip_seconds", 80)),
                                              str(reference) if reference.exists() else None, given.get("reference_name") or "reference")})
        if url.path == "/api/delete":
            folder = OWN / Path(asked.get("id", "")).name
            if (folder / "result.json").exists(): shutil.rmtree(folder)
            return self.send({"ok": True})
        self.send({"error": "Not found."}, status=404)

    def log_message(self, *words): pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TinyChord's app: live chords and recordings, in the browser.")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--mic", action="store_true")
    parser.add_argument("--stream", action="store_true", help="laptop sessions run the streaming model, unless the page asks otherwise")
    parser.add_argument("--file", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--model", default="distilled_every4")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    parser.parse_args(namespace=settings)
    if not model_data(settings.model).exists(): sys.exit(f"models/{settings.model}/data.bin does not exist. The models are the folders of models/.")
    OWN.mkdir(parents=True, exist_ok=True)
    settings.start = {"view": "recording" if settings.file else "live", "live": "daisy" if settings.live else "laptop" if settings.mic else None, "job": None}
    if settings.file:
        if not settings.file.exists(): sys.exit(f"{settings.file} does not exist")
        folder = OWN / slug(settings.file.stem)
        folder.mkdir(parents=True, exist_ok=True)
        if settings.reference and settings.reference.exists(): shutil.copy(settings.reference, folder / "reference.lab")
        settings.start["job"] = start_job(settings.file.name, settings.file.resolve(), folder, reference=str(folder / "reference.lab") if (folder / "reference.lab").exists() else None,
                                          reference_name=settings.reference.name if settings.reference else None)
    server = None
    for number in range(settings.port, settings.port + 10):
        try: server = ThreadingHTTPServer(("127.0.0.1", number), Handler); break
        except OSError: continue
    if server is None: sys.exit(f"ports {settings.port} to {settings.port + 9} are taken")
    address = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"TinyChord is at {address}. Ctrl-C here closes it.", flush=True)

    def close(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGINT, close)
    signal.signal(signal.SIGTERM, close)
    if not settings.no_open: subprocess.run(["open", address])
    try: server.serve_forever()
    except KeyboardInterrupt:
        print("\nClosing.")
        if live is not None and live.running: live.stop()  # the Daisy is told to stop listening before the app goes
        script = deploy.get("script")
        if script is not None and script.poll() is None:
            if deploy["sent"]: print("A model is still being sent to the Daisy Pod. tools/flash.sh carries on by itself: leave it plugged in until `pgrep -f dfu_send` shows nothing.")
            else: os.killpg(script.pid, signal.SIGTERM)  # it was still waiting for the board, and has written nothing
    finally:
        if programs.get("folder"): shutil.rmtree(programs["folder"], ignore_errors=True)
