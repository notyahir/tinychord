"""TinyChord's app, in the browser: live chords and recordings. ./chords opens it.

  ./chords                  the app
  ./chords --live           the app, with the Daisy already listening to its line input
  ./chords --mic            the app, with the laptop's sound input already running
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

Recording. An audio file is cut into clips and run through the board's code on the laptop and, if the Daisy
is plugged in and holds the model, on the Daisy too, clip by clip, as tools/app/chords_of.py does. Each result is
kept in eval/own/<id>/ (result.json, chords.lab, and the audio if it was dropped onto the page).

Models. The app works with one model at a time, --model at the start. The page can choose another folder of
models/; if the Daisy holds a different model, the chosen one is sent first, by tools/flash.sh (send_model).

Options: --live, --mic, --file FILE (with --reference FILE.lab to score it), --model NAME (default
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.dont_write_bytecode = True  # leave the thesis repo and the model folder untouched
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # tools/, for its other folders: -I leaves it off the path

import numpy as np

from board.board_check import (FRAMES_PER_SECOND, MAX_KEYS, SHOWN, asked_for, audio_from_board, check_room, features_on_laptop, fingerprint, first_difference, from_frames,
                         keys_needed, per_frame, read_answer, run_on_board_patiently, run_on_laptop)
from app.chords_live import chords_in, inputs
from app.chords_of import ATTENTION, POOL, board_with, network_bytes
from score.evaluate import ALL_BINS, HOP, REPO, SAMPLE_RATE, board_audio, build_frontend, build_runner, data_of, frame_step, frames_in, read_lab, write_lab

HERE = Path(__file__).absolute().parent / "page"
OWN = REPO / "eval/own"
KINDS = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".ogg": "audio/ogg", ".aiff": "audio/aiff", ".aif": "audio/aiff"}

board_lock = threading.Lock()  # one thing talks to the Daisy at a time
programs = {}  # the two laptop programs, built once: "runner" and "frontend"
jobs = {}  # recordings being worked on or just finished, by id
deploy = {"running": False}  # the model being sent to the Daisy, or what came of the last one
settings = argparse.Namespace()


# The laptop builds of the board's code, made on first use and kept while the app runs.
def built():
    if not programs:
        programs["folder"] = tempfile.mkdtemp(prefix="tinychord_app_")
        programs["runner"], programs["frontend"] = build_runner(programs["folder"]), build_frontend(programs["folder"])
    return programs["runner"], programs["frontend"]


# The data file of the model in models/<name>.
def model_data(name):
    return data_of("board" if name == "full" else f"board_{name}")


# Whether the Daisy is there and holds the model, asked afresh unless it is busy. The port is closed again.
def board_status():
    if not board_lock.acquire(blocking=False): return {"connected": True, "busy": True, "why": "the Daisy is in use"}
    try:
        port, why = board_with(model_data(settings.model))
        if port is not None: os.close(port)
        return {"connected": port is not None, "busy": False, "why": why or ""}
    finally: board_lock.release()


# ------------------------------------------------------------------------------------------------------------
# Live


class Live:
    """One live session. `rows` is what has been settled, `tail` what the newest window still shows after it."""

    def __init__(self, source, window, where):
        self.source, self.window, self.where = source, window, where
        self.rows, self.tail, self.settled = [], [], 0.0
        self.level, self.took, self.heard, self.at = 0.0, 0.0, 0.0, 0.0
        self.note, self.check, self.error, self.work = "", None, "", 0.0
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
                "windows": self.windows, "note": self.note, "check": self.check, "error": self.error, "saved": self.saved}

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
    """The Daisy listens to its own line input and names the chords itself; this only reads what it prints."""

    def listen(self):
        data = model_data(settings.model)
        step, frames = frame_step(data), frames_in(self.window)
        with board_lock:
            port, why = board_with(data)
            if port is None: raise SystemExit(f"The Daisy cannot be used: {why}.")
            try:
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
                        if refused: raise SystemExit("The Daisy says: " + refused[0])
                        began = [line for line in lines if line.startswith("live window ends")]
                        if began:
                            answer, words = read_answer(lines), began[0].split()
                            answer["quiet"] = any(line.startswith("live quiet") for line in lines)
                            end, length = int(words[5].rstrip(",")) / SAMPLE_RATE, answer["frames"] / FRAMES_PER_SECOND
                            self.level = float(words[-1])
                            self.took = [int(line.split()[3]) / 1000 for line in lines if line.startswith("live window took")][0]
                            self.work = (answer.get("frontend_ms", 0) + answer.get("network_ms", 0) + answer.get("decoder_ms", 0)) / 1000
                            self.note = "The Daisy hears silence. Is something plugged into the Pod's line input, and playing?" if answer["quiet"] else ""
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
                        chords, _, _, prints = run_on_laptop(runner, data, clip, POOL, ATTENTION, folder, 1)
                    intact = last["fingerprint"] == fingerprint(np.ascontiguousarray(clip[::step]).tobytes()) and last.get("audio_fingerprint") == fingerprint(heard.tobytes())
                    same = count if last["quiet"] else sum(a == b for a, b in zip(per_frame(chords, count), per_frame(last["chords"], count)))
                    self.check = {"same": same, "frames": count, "intact": intact, "quiet": last["quiet"], "differ": "nowhere" if last["quiet"] else first_difference(prints, last["prints"])}
            finally: os.close(port)


class LaptopLive(Live):
    """A sound input of this laptop (or a file standing in for one), through the board's code on the laptop."""

    def __init__(self, source, window, where, command):
        self.command, self.sound, self.count = command, np.zeros(0, dtype=np.int16), 0
        self.lock = threading.Lock()  # sound and count change together: whoever reads both holds this
        super().__init__(source, window, where)

    # Reads the sound as it comes and keeps its last twenty minutes. Runs in its own thread until ffmpeg ends.
    def hear(self, process):
        while True:
            piece = process.stdout.read(2 * 1024)
            if not piece: return
            with self.lock:
                self.sound = np.concatenate([self.sound, np.frombuffer(piece[:len(piece) // 2 * 2], dtype=np.int16)])[-20 * 60 * SAMPLE_RATE:]
                self.count += len(piece) // 2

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
                    self.note = ("The input is silent. If this is the microphone, macOS may be asking, or may have refused: System Settings, Privacy & Security, Microphone."
                                 if time.time() - silent_since > 4 else "")
                    names, _ = chords_in(samples, folder, runner, frontend, data, 1)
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
        result = {"id": folder.name, "name": name, "created": time.time(), "seconds": len(heard) / SAMPLE_RATE, "model": settings.model, "model_mb": network_bytes(model_data(settings.model)) / 1e6,
                  "clip_seconds": self.window, "shifts": 1, "rows": rows, "laptop_seconds": None, "board": None, "reference": None, "audio": str(folder / "audio.wav"),
                  "live": f"Named live from {self.where}, in windows of {self.window:g} s, by the board's code on the laptop.", **peaks_of(heard)}
        (folder / "result.json").write_text(json.dumps(result))
        self.saved = folder.name
        return folder.name


live = None


# Starts the live session the page asked for: the Daisy, a file replayed, or one of the laptop's sound inputs.
def start_live(asked):
    global live
    if live is not None and live.running: return {"error": "A live session is already running."}
    if deploy["running"]: return {"error": "A model is being sent to the Daisy. Wait until it is done."}
    window = float(asked.get("window") or (5 if asked.get("source") == "daisy" else 20))
    if asked.get("source") == "daisy":
        live = DaisyLive("daisy", window, "the Daisy's line input")
    elif asked.get("source") == "replay":
        path = Path(asked.get("path", ""))
        if not path.exists(): return {"error": f"{path} does not exist."}
        live = LaptopLive("replay", window, f"{path.name}, replayed", ["-re", "-i", str(path)])
    else:
        found = inputs()
        chosen = [(number, name) for number, name in found if str(asked.get("input")) == str(number)]
        live = LaptopLive("laptop", window, chosen[0][1] if chosen else "the default sound input", ["-f", "avfoundation", "-i", f":{chosen[0][0] if chosen else 'default'}"])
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
        if keys_needed(clip_frames, step, POOL) > MAX_KEYS: raise SystemExit(f"Clips of {job['clip_seconds']:g} s need more attention keys than the board has room for.")
        job["stage"] = "Reading the sound"
        try: music, _ = librosa.load(job["audio"], sr=SAMPLE_RATE, mono=True)
        except Exception as wrong: raise SystemExit(f"{job['name']} could not be read as sound ({type(wrong).__name__}: {wrong}).".replace(": )", ")"))  # librosa's own words are often empty
        if len(music) < HOP: raise SystemExit("There is less than one frame of sound in that file.")
        total = 1 + len(music) // HOP
        samples, seconds = board_audio(music, total), total / FRAMES_PER_SECOND
        runner, frontend = built()
        folder = Path(job["folder"])
        with tempfile.TemporaryDirectory() as work:
            job["stage"] = "The board's code on the laptop"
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
                port, why = board_with(data)
                if port is None: result["board"] = {"used": False, "why": why}
                else:
                    try:
                        board, board_ms, intact, clips = [], 0.0, True, -(-total // clip_frames)
                        for number, first in enumerate(range(0, total, clip_frames)):
                            frames = min(clip_frames, total - first)
                            job["stage"] = f"The Daisy: clip {number + 1} of {clips}, {frames / FRAMES_PER_SECOND:.0f} s of sound"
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


# The models that can be chosen: the folders of models/ with a data.bin, and how many MB of each file are the
# network. One made with linear attention is left out: the board's program was not built for it.
def models():
    return [{"name": path.parent.name, "mb": network_bytes(path) / 1e6} for path in sorted((REPO / "models").glob("*/data.bin")) if "linattn" not in path.parent.name]


# Whether a Daisy sits in its bootloader, waiting for a program. It has no serial port then, but dfu-util sees
# it, at the address tools/flash.sh looks for.
def waiting_for_flash():
    try: found = subprocess.run(["dfu-util", "-l"], capture_output=True, text=True).stdout
    except FileNotFoundError: return False
    return any("Found DFU" in line and "0x90040000" in line for line in found.splitlines())


# What the page is told about the model being sent.
def deploy_state():
    return {key: deploy.get(key) for key in ("running", "name", "stage", "progress", "result", "failed")}


# Runs tools/flash.sh for this model file, as it is run by hand: DATA=models/<name>/data.bin tools/flash.sh
# chordformer 30. That sends the model if the board does not have this file, flashes the program again, and
# listens for 30 s while the board checks itself against PyTorch's answer for the clip inside the model's
# file. Leaves its progress in `deploy` and returns what the script said, and its last lines.
# The script gets a process group of its own, so that Ctrl-C in the app's terminal does not cut a transfer:
# a cut one leaves half a model on the board. It does not get a session of its own: started that way it is
# killed by a hang-up signal the moment the board leaves its port to restart.
def flash(data):
    script = subprocess.Popen([str(REPO / "tools/flash.sh"), "chordformer", "30"], env=dict(os.environ, DATA=str(data.resolve())), stdin=subprocess.DEVNULL,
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
        deploy["stage"] = "Flashed. The Daisy is starting and checking itself" if "Flashed chordformer." in text else re.sub(r"\s+", " ", re.sub(r"\[[= ]*\]", " ", lines[-1]))[:160]
    code = script.wait()
    return text, f"tools/flash.sh ended with {f'signal {-code}' if code < 0 else f'code {code}'}. Its last words: " + " / ".join(lines[-3:]) + "."


# Makes `name` the app's model. If a Daisy is plugged in and does not hold it, the model is sent first (flash
# above). Runs in its own thread and leaves its progress and then its result in `deploy`. A Daisy that waits
# in its bootloader with no program running is sent to as well: a send that was cut leaves it so.
def send_model(name):
    data, began = model_data(name), time.time()
    try:
        with board_lock:
            deploy["stage"] = "Asking the Daisy what it holds"
            port, why = board_with(data)
            if port is not None:
                os.close(port)
                settings.model = name
                deploy["result"] = f"The Daisy already holds {name}. Nothing was sent."
            elif why.startswith("another") or (why.startswith("no board") and not waiting_for_flash()):  # this laptop can still use the model
                settings.model = name
                deploy["result"] = f"The app uses {name} now, on this laptop. Nothing was sent to the Daisy: {why}."
            else:
                text, ended = flash(data)
                if "Flashed chordformer." not in text: raise SystemExit(ended)
                deploy["stage"] = "Asking the Daisy what it holds now"
                port, why = board_with(data)
                if port is None: raise SystemExit(f"The model was sent, but the Daisy does not show it: {why}.")
                os.close(port)
                settings.model = name
                check = [line.strip() for line in text.splitlines() if line.startswith("chords against PyTorch")]
                deploy["result"] = (f"The Daisy holds {name}. Sending and checking took {(time.time() - began) / 60:.1f} minutes. "
                                    + (f"The Daisy's own check, {check[-1]}." if check else "The Daisy printed no check of itself in 30 s."))
    except SystemExit as stopped: deploy["failed"] = str(stopped) + (" The Daisy may be left without a whole model or program: send a model again before using it." if deploy["sent"] else "")
    except Exception as wrong: deploy["failed"] = f"{type(wrong).__name__}: {wrong}"
    deploy.update(running=False, stage="", progress=None, script=None)


# Starts send_model in a thread of its own, unless a send, a live session or a recording is under way.
def start_model(name):
    if name not in [model["name"] for model in models()]: return {"error": f"There is no model {name} that can be sent."}
    if deploy["running"]: return {"error": "A model is already being sent."}
    if live is not None and live.running: return {"error": "Stop listening first."}
    if any(not job["done"] for job in jobs.values()): return {"error": "A recording is being worked on. Wait until it is done."}
    deploy.clear()
    deploy.update(running=True, name=name, stage="Starting", progress=None, result=None, failed=None, sent=False, script=None)
    threading.Thread(target=send_model, args=(name,), daemon=True).start()
    return {"started": True}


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
            data = model_data(settings.model)
            return self.send({"model": settings.model, "model_mb": network_bytes(data) / 1e6, "step": frame_step(data), "board": board_status(), "inputs": inputs(), "start": settings.start})
        if url.path == "/api/live": return self.send(live.state() if live is not None else {"running": False, "rows": [], "tail": [], "now": ""})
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
        if url.path == "/api/model": return self.send(start_model(json.loads(sent or b"{}").get("name", "")))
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
            if deploy["running"]: return self.send({"error": "A model is being sent to the Daisy. Wait until it is done."})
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
            if deploy["sent"]: print("A model is still being sent to the Daisy. tools/flash.sh carries on by itself: leave the board plugged in until `pgrep -f dfu_send` shows nothing.")
            else: os.killpg(script.pid, signal.SIGTERM)  # it was still waiting for the board, and has written nothing
    finally:
        if programs.get("folder"): shutil.rmtree(programs["folder"], ignore_errors=True)
