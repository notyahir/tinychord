"""Run real clips on the Daisy and on the laptop, and compare chords, time and accuracy.

  $PY -I tools/board/board_check.py jsir

Run from the repo root with the board plugged in and running firmware/chordformer. The datasets are those of
tools/score/evaluate.py. One clip from the middle of each of a few recordings runs through the same C++ network
and decoder twice: built for the laptop (tools/laptop/run_clips.cpp), and on the board, which gets the spectrogram over
USB. Both answers are scored with the thesis repo's scorer, which is only read. Rows go to
eval/results/<dataset>/board_check_<setting>.csv, and the chords to eval/board_check/<dataset>/<setting>/.

Options:
  --clips N             default 10 recordings, spread across the dataset; --recording NAME ... names them
  --clip-seconds S      default 20. Over 23 s needs a pool above 1, or a model that reads every N-th frame.
  --pool P              default 1: how many frames read share one attention key (the board holds 1024 keys).
                        The board uses 4: with a model that reads every 4th frame, one key per 0.37 s of sound.
  --model NAME          default full: the model on the board. The laptop runs models/NAME/data.bin; if the
                        board holds another model, the numbers differ from block 1 on.
  --features board      send the clip's audio (16-bit, 22,050 Hz): each machine computes the spectrogram with
                        the board's front end. board_read computes only the frames the model reads, as in
                        tools/score/evaluate.py; board_kept computes every frame and keeps only those.
  --attention 16        attention's products on 16-bit whole numbers, on both machines (default float)
  --shifts N            default 1: runs per clip, on the input slid by 0, -1, +1, ... semitones, averaged
  --tuning              the input follows each clip's tuning, on both machines
  --cents C             retune each recording's sound by C cents first (33.33 is a third of a semitone sharp),
                        so that --tuning has something to find. Needs the board's front end; not with --whole.
  --memory              add to each row how far each of the board's buffers and its stack reached on that clip
  --tag NAME            add _NAME to the file names, which keeps an earlier run of the same setting
  --whole               every clip of every recording, in files named board_whole, scored as tools/score/evaluate.py
                        does. JSIR takes the board about nine hours; run again after a stop, it goes on.
"""
import argparse
import glob
import os
import re
import select
import struct
import subprocess
import sys
import tempfile
import termios
import time
from pathlib import Path

sys.dont_write_bytecode = True  # leave the thesis repo and the model folder untouched
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # tools/, for its other folders: -I leaves it off the path

import numpy as np

from score.evaluate import ALL_BINS, DATASETS, FIRST_BIN, HOP, REPO, SAMPLE_RATE, board_audio, build_frontend, build_runner, data_of, features_of, frame_step, frames_in, read_lab, recordings_of, reference_of, setting_name, write_lab

FRAMES_PER_SECOND = SAMPLE_RATE / HOP
MAX_FRAMES, MAX_KEYS = 3456, 1024  # kMaxFrames and kMaxKeys in firmware/chordformer/chordformer.cpp: frames the model reads at once, and attention keys
MAX_CLIP_FRAMES = 4 * MAX_FRAMES  # kMaxClipFrames there: frames of sound in one clip, 320 s


# Stops with a message when a clip of this many frames, read every step-th frame, does not fit on the board.
def check_room(frames, step):
    if frames > MAX_CLIP_FRAMES: sys.exit(f"the board has room for clips of {MAX_CLIP_FRAMES} frames, {MAX_CLIP_FRAMES / FRAMES_PER_SECOND:.0f} s")
    if -(-frames // step) > MAX_FRAMES: sys.exit(f"the model reads every {step}-th frame, so it can take at most {MAX_FRAMES * step} frames, {MAX_FRAMES * step / FRAMES_PER_SECOND:.0f} s")
SHOWN = ["root", "maj_or_min", "true_sevenths", "mirex_majmin", "mirex_sevenths"]  # the scoring rules to report: the ladder's first, MIREX's beside
STAGES = ["block 1", "block 2", "block 3", "block 4", "scores", "log-probabilities", "chords"]  # where fingerprints are taken, in order
WHOLE_ATTENTION = 0x10000  # kWholeAttention in firmware/common/clip_inbox.h: added to the pool to ask for 16-bit attention
ONE_MORE_SHIFT = 0x20000   # kOneMoreShift there: added once for every shift beyond the first
FOLLOW_TUNING = 0x1000000  # kFollowTuning there: added to have the input follow the clip's tuning
FRONT_END = {"board_read": 0x2000000, "board_kept": 0x4000000}  # kComputeReadFrames and kKeepReadFrames there: how the board's front end keeps frames


# How many attention keys a clip needs on the board: one for every `pool` of the frames the model reads, and a
# model made for a slower frame rate reads every step-th frame.
def keys_needed(frames, step, pool):
    return -(-(-(-frames // step)) // pool)


# The serial ports a Daisy can be on. A Daisy's port is named after its chip's serial number: 12 hex digits and one
# more digit. Another serial device on USB, a debug probe for one, is named otherwise, and is left out when a port
# with a Daisy's name is there.
def board_ports():
    ports = sorted(glob.glob("/dev/cu.usbmodem*"))
    return [port for port in ports if re.fullmatch(r"/dev/cu\.usbmodem[0-9A-F]{12}\d", port)] or ports


# Opens the board's serial port so that bytes pass through unchanged in both directions, and waits until the board
# serves the laptop. A board that nobody asked for anything names live chords by itself. It ends that when a program
# opens its port, after the window it is on, and prints nothing until then. So a stop is sent first: its answer,
# "clip done", comes once the board serves the laptop, at once from one that already does. What the board printed
# up to there is dropped. A board that does not answer is returned as it is, and the caller finds that out.
def open_board(patience=20):
    ports = board_ports()
    if not ports: sys.exit("no board found. Plug in the Daisy running firmware/chordformer.")
    port = os.open(ports[0], os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    settings = termios.tcgetattr(port)
    settings[0] = settings[1] = settings[3] = 0  # no translation, no flow-control characters, no echo
    settings[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    termios.tcsetattr(port, termios.TCSANOW, settings)
    os.write(port, b"tinychord:stop")
    text, started = b"", time.monotonic()
    while b"clip done" not in text and time.monotonic() - started < patience:
        if select.select([port], [], [], 0.5)[0]:
            try: text += os.read(port, 65536)
            except BlockingIOError: pass
    while select.select([port], [], [], 0.2)[0]:  # the rest of that answer, and of a live window a cut-off run left going
        try: os.read(port, 65536)
        except BlockingIOError: break
    return port


# The same fingerprint the board computes (FNV-1a), to show that the spectrogram arrived unchanged.
def fingerprint(data):
    value = 2166136261
    for byte in data: value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return value


# What the board is asked for with a clip, as the one number it reads: the pool, 16-bit attention or not, how
# many shifts to average, whether the input follows the clip's tuning, and which frames its front end keeps.
def asked_for(pool, attention, shifts=1, tuning=False, kind="board"):
    return pool + (WHOLE_ATTENTION if attention == "16" else 0) + (shifts - 1) * ONE_MORE_SHIFT + (FOLLOW_TUNING if tuning else 0) + FRONT_END.get(kind, 0)


# Sends one clip to the board, as a spectrogram or, when samples are given, as audio. Returns the lines it prints
# back, and how many seconds the sending and the whole exchange took.
def run_on_board(port, features, pool, attention, samples=None, shifts=1, patience=900, tuning=False, kind="board"):
    asked = asked_for(pool, attention, shifts, tuning, kind)
    if samples is None: return exchange(port, b"tinychord:clip" + struct.pack("<II", len(features), asked) + features.tobytes(), patience)
    # Audio: the header first. firmware/chordformer_256k keeps no sound and answers "need N samples" for each piece;
    # firmware/chordformer says nothing and takes the whole clip.
    os.write(port, b"tinychord:audio" + struct.pack("<II", len(features), asked))
    raw, started, text = samples.tobytes(), time.monotonic(), b""
    while time.monotonic() - started < 0.5 and b"need " not in text:
        if select.select([port], [], [], 0.05)[0]:
            try: text += os.read(port, 4096)
            except BlockingIOError: pass
    if b"need " not in text:
        lines, sending, took = exchange(port, raw, patience)
        return text.decode(errors="replace").splitlines() + lines, sending, took
    return in_pieces(port, raw, text, started, patience)


# Sends a clip's sound to firmware/chordformer_256k the way it asks for it, a piece at a time ("need N samples"), and
# collects what it prints until it says the clip is done. Returns the lines, and the seconds the sending and the
# whole exchange took.
def in_pieces(port, raw, text, started, patience):
    at, kept = 0, b""
    while time.monotonic() - started < patience:
        if select.select([port], [], [], 0.5)[0]:
            try: text += os.read(port, 65536)
            except BlockingIOError: pass
        while b"\n" in text:
            line, text = text.split(b"\n", 1)
            words = line.split()
            if len(words) == 3 and words[0] == b"need" and words[2].startswith(b"samples"):
                piece, sent = raw[at:at + 2 * int(words[1])], 0
                while sent < len(piece):
                    if not select.select([], [port], [], 2.0)[1]: continue
                    try: sent += os.write(port, piece[sent:sent + 4096])
                    except BlockingIOError: pass
                at += len(piece)
                continue
            kept += line + b"\n"
            if b"clip done" in line:
                took = time.monotonic() - started
                return kept.decode(errors="replace").splitlines(), took, took
    sys.exit("the board did not answer within the time allowed. It printed:\n" + kept.decode(errors="replace")[-600:])


# Sends a message to the board and collects what it prints until it says the clip is done. Returns the lines,
# and how many seconds the sending and the whole exchange took.
def exchange(port, message, patience):
    sent, text, started, sending = 0, b"", time.monotonic(), None
    while time.monotonic() - started < patience:
        # Step 1: wait until the board has printed something or can take more bytes
        readable, writable, _ = select.select([port], [port] if sent < len(message) else [], [], 1.0)

        # Step 2: send the next piece
        if writable:
            try: sent += os.write(port, message[sent:sent + 4096])
            except BlockingIOError: pass
            if sent == len(message): sending = time.monotonic() - started

        # Step 3: collect what the board printed, and stop at the end of its answer
        if readable:
            try: text += os.read(port, 4096)
            except BlockingIOError: pass
        if b"clip done" in text: return text.decode(errors="replace").splitlines(), sending, time.monotonic() - started
    sys.exit(f"the board did not answer within {patience} s. Is it running firmware/chordformer? It printed:\n" + text.decode(errors="replace"))


# Asks the board for the audio of the last clip it was sent as audio or recorded itself, as it kept it: 16-bit
# samples, 22,050 a second. It answers "heard N samples", the samples as raw bytes, then "clip done".
def audio_from_board(port, patience=120):
    os.write(port, b"tinychord:heard")
    text, started = b"", time.monotonic()
    while time.monotonic() - started < patience:
        if select.select([port], [], [], 1.0)[0]:
            try: text += os.read(port, 65536)
            except BlockingIOError: pass
        line = text.find(b"heard ")
        end = text.find(b"\n", line) if line >= 0 else -1
        if end < 0: continue
        count = 2 * int(text[line:end].split()[1])
        if b"clip done" in text[end + 1 + count:]: return np.frombuffer(text[end + 1:end + 1 + count], dtype=np.int16)
    sys.exit(f"the board did not send its audio back within {patience} s")


# Opens the board's port again once it is there, after a wait that lets a board that restarted finish its
# self-check and give up on a clip that stopped arriving. What the board printed meanwhile is thrown away.
def open_board_again(old_port):
    try: os.close(old_port)
    except OSError: pass
    time.sleep(20)
    for _ in range(60):
        if board_ports(): break
        time.sleep(5)
    port = open_board()
    while select.select([port], [], [], 2.0)[0]:
        try: os.read(port, 65536)
        except OSError: break
    return port


# Runs one clip on the board and reads its answer. If the board stays silent, its port goes away or the clip
# did not arrive whole, the port is opened again and the clip is sent again, up to three times in all: a run
# of many hours should get past a cable glitch or a board that restarted. A clip the board refuses is not sent
# again: the refusal is its answer. Returns the port, which may be a new one, the answer, and the seconds the
# sending and the whole exchange took.
def run_on_board_patiently(port, features, pool, attention, samples, shifts, tuning=False, kind="board"):
    sent = fingerprint((features if samples is None else samples).tobytes())
    for attempt in range(3):
        try:
            lines, sending_s, exchange_s = run_on_board(port, features, pool, attention, samples, shifts, 600, tuning, kind)
            answer = read_answer(lines)
            if answer.get("fingerprint" if samples is None else "audio_fingerprint") == sent: return port, answer, sending_s, exchange_s
            problem = "the clip did not arrive whole"
        except (SystemExit, OSError) as error:
            if str(error).startswith("the board says:"): raise
            problem = (str(error).splitlines() or ["the board's port went away"])[0]
        print(f"  {problem}. Opening the port again for try {attempt + 2}.", flush=True)
        port = open_board_again(port)
    sys.exit("the board failed three times on one clip")


# Picks the times and the chords out of what the board printed for one clip.
def read_answer(lines):
    answer = {"chords": []}
    for line in lines:
        words = line.split()
        # The line that opens an answer. Chords printed before it belong to something else.
        if line.startswith("clip ") and "features" in line: answer.update(frames=int(words[1]), fingerprint=int(words[-1], 16), chords=[], stream="in the stream" in line)
        if line.startswith("clip refused"): sys.exit("the board says: " + line)
        if line.startswith("audio "): answer["audio_fingerprint"] = int(words[1], 16)
        if line.startswith("tuning "): answer["tuning"] = int(words[1])
        if line.startswith("front end ran in"): answer["frontend_ms"] = 1000 * float(words[4])
        # Printed only with FRONTEND_PARTS: microseconds in the halving filters, the frames' bins, the FFTs
        if line.startswith("front end parts us:"): answer["frontend_parts_ms"] = [int(words[i]) / 1000 for i in (5, 7, 9)]
        if line.startswith("network ran in"): answer["network_ms"] = 1000 * float(words[3])
        if line.startswith("feed-forward"): answer.update(feed_forward_ms=int(words[1]), convolution_ms=int(words[4]), attention_ms=int(words[7]), output_ms=int(words[10]))
        if line.startswith("decoder ran in"): answer["decoder_ms"] = int(words[3])
        if line.startswith("prints "): answer["prints"] = words[1:]
        if line.startswith("chord "): answer["chords"].append((float(words[1]), float(words[2]), words[3]))
    return answer


# Runs one clip's audio through the laptop build of the board's front end. Returns its spectrogram and the
# milliseconds that took. With a step above 1 only every step-th frame is computed; the rest read as silence.
def features_on_laptop(frontend, samples, folder, step=1):
    audio_file, feature_file = Path(folder) / "clip.s16", Path(folder) / "clip_frontend.f32"
    samples.tofile(audio_file)
    printed = subprocess.run([frontend, str(audio_file), str(len(samples) // HOP), str(feature_file)] + ([str(step)] if step > 1 else []), check=True, capture_output=True, text=True).stdout.split()
    return np.fromfile(feature_file, dtype=np.float32).reshape(-1, ALL_BINS), float(printed[1])


# Runs one clip through the laptop build of the board's code. Returns its chords, the network's and the
# decoder's milliseconds, and its stage fingerprints.
def run_on_laptop(runner, data, features, pool, attention, folder, shifts=1, tuning=False, change=0, seventh=0):
    feature_file, lab = Path(folder) / "clip.f32", Path(folder) / "clip.lab"
    features.tofile(feature_file)
    turned = ["-", "-", str(change), str(seventh)] if change or seventh else []  # the Pod's two knobs, where a live window had them off the middle
    printed = subprocess.run([runner, str(data), str(feature_file), str(len(features)), str(lab), "0", str(pool), attention, str(shifts), "1" if tuning else "0", *turned], check=True, capture_output=True, text=True).stdout.split()
    return read_lab(lab), float(printed[1]), float(printed[4]), printed[printed.index("prints") + 1:][:len(STAGES)]


# The first stage at which two lists of fingerprints differ, or "nowhere".
def first_difference(ours, theirs):
    for stage, a, b in zip(STAGES, ours, theirs):
        if a != b: return stage
    return "nowhere"



# One chord name per frame, from (start, end, name) rows whose times fall on frame boundaries.
def per_frame(rows, frames):
    names = [""] * frames
    for start, end, name in rows:
        for frame in range(round(start * FRAMES_PER_SECOND), min(round(end * FRAMES_PER_SECOND), frames)): names[frame] = name
    return names


# Rows built back from one chord name per frame, starting at a given time. The board cuts the times it prints
# to a millisecond and the laptop rounds them, so both answers are put on exact frame boundaries first.
def from_frames(names, start):
    rows, first = [], 0
    for frame in range(1, len(names) + 1):
        if frame == len(names) or names[frame] != names[first]:
            rows.append((start + first / FRAMES_PER_SECOND, start + frame / FRAMES_PER_SECOND, names[first]))
            first = frame
    return rows


# The part of a reference that falls between two times.
def crop(rows, start, end):
    return [(max(s, start), min(e, end), label) for s, e, label in rows if e > start and s < end]


# The recording's sound (22,050 samples a second) raised by `cents`, by playing the same samples faster: fewer
# samples at the same rate. Also returns how many seconds of the recording one second of that sound holds.
def retuned(music, cents):
    from fractions import Fraction
    from scipy.signal import resample_poly
    ratio = Fraction(2.0 ** (-cents / 1200.0)).limit_denominator(1000)
    return resample_poly(music, ratio.numerator, ratio.denominator).astype(np.float32), ratio.denominator / ratio.numerator


# Saves one row per clip. It runs after every clip, so a run that stops keeps what it has measured. `kept`
# holds the lines an earlier run of the same setting left, which go first.
def save_rows(rows, path, kept=()):
    path.write_text(",".join(rows[0]) + "\n" + "".join(line + "\n" for line in kept)
                    + "".join(",".join(f"{value:.6g}" if isinstance(value, float) else str(value) for value in row.values()) + "\n" for row in rows))


# The lines a stopped --whole run left for the recordings it finished. A recording is finished once its chords
# from the board are written, which happens after its last clip.
def finished_lines(path, out_dir):
    if not path.exists(): return []
    lines = path.read_text().splitlines()
    # Each row ends with the scores of SHOWN, the laptop's then the board's. A file written with other rules
    # cannot be continued: its rows would not line up with the new ones.
    scores = [f"{machine}_{rule}" for machine in ("laptop", "board") for rule in SHOWN]
    if lines[0].split(",")[-len(scores):] != scores:
        sys.exit(f"{path.relative_to(REPO)} was written with other scoring rules than {', '.join(SHOWN)}. Move it aside to start again.")
    return [line for line in lines[1:] if (out_dir / f"{line.split(',')[0]}.board.lab").exists()]


# Reads a results file back: one row per clip, with numbers as numbers.
def read_rows(path):
    def value_of(text):
        try: return float(text)
        except ValueError: return text
    lines = [line.split(",") for line in path.read_text().splitlines()]
    return [{key: value_of(value) for key, value in zip(lines[0], line)} for line in lines[1:]]


if __name__ == "__main__":
    from scorer import score  # the thesis repo's: scoring a dataset needs it, importing this file does not
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--clips", type=int, default=10)
    parser.add_argument("--clip-seconds", type=float, default=20.0)
    parser.add_argument("--pool", type=int, default=1)
    parser.add_argument("--recording", nargs="+")
    parser.add_argument("--model", default="full")
    parser.add_argument("--features", choices=["recording", "board", "board_kept", "board_read"], default="recording")
    parser.add_argument("--attention", choices=["float", "16"], default="float")
    parser.add_argument("--shifts", type=int, default=1)
    parser.add_argument("--whole", action="store_true")
    parser.add_argument("--tuning", action="store_true")
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--tag")
    parser.add_argument("--cents", type=float, default=0.0)
    args = parser.parse_args()
    if args.cents and (args.features == "recording" or args.whole): sys.exit("--cents needs the board's spectrogram (it retunes the sound) and does not go with --whole")
    setting = (setting_name(args.clip_seconds, 0, args.pool, args.features, args.attention, args.shifts, "on" if args.tuning else "off")
               + (f"_cents_{args.cents:+g}" if args.cents else "") + ("" if args.model == "full" else f"_{args.model}") + (f"_{args.tag}" if args.tag else ""))
    data = data_of("board" if args.model == "full" else f"board_{args.model}")
    if not data.exists(): sys.exit(f"{data.relative_to(REPO)} does not exist")

    # Step 1: pick the recordings: a few spread evenly through the dataset, the ones named, or all (--whole)
    recordings = recordings_of(args.dataset)
    chosen = recordings if args.whole else [recordings[i * len(recordings) // args.clips] for i in range(args.clips)]
    if args.recording: chosen = [(name, audio) for name, audio in recordings if name in args.recording]
    clip_frames = frames_in(args.clip_seconds)
    check_room(clip_frames, frame_step(data))
    kind = "board_whole" if args.whole else "board_check"
    out_dir = REPO / "eval" / kind / args.dataset / setting
    out_dir.mkdir(parents=True, exist_ok=True)
    results = REPO / "eval/results" / args.dataset / f"{kind}_{setting}.csv"
    results.parent.mkdir(parents=True, exist_ok=True)
    kept = finished_lines(results, out_dir) if args.whole else []
    finished = {line.split(",")[0] for line in kept}
    if finished: print(f"{len(finished)} recordings were finished by an earlier run and are kept", flush=True)
    port = open_board()
    if args.memory: exchange(port, b"tinychord:memory", 120)  # fills the buffers with the pattern; this first report means nothing

    rows, wide = [], max(len(name) for name, _ in chosen) + 2
    with tempfile.TemporaryDirectory() as folder:
        runner, frontend = build_runner(folder), build_frontend(folder)
        print(f"{'recording':{wide}s}{'start s':>9s}{'frames':>8s}{'laptop s':>10s}{'board s':>9s}{'slower':>8s}{'same chords':>14s}{'spectrogram':>13s}  numbers first differ at", flush=True)
        for name, audio_path in chosen:
            if name in finished: continue

            # Step 2: the spectrogram of the whole recording, then the clip in the middle, or with --whole every
            # clip, cut where the dataset evaluation cuts. A recording shorter than the clip length gives a
            # shorter clip, so the room for attention keys is checked per clip.
            song, features = features_of(audio_path)
            music, stretch = retuned(song.music, args.cents) if args.cents else (song.music, 1.0)
            total = 1 + len(music) // HOP if args.cents else len(features)  # frames in the sound the board gets
            firsts = range(0, total, clip_frames) if args.whole else [total // 2 // clip_frames * clip_frames]
            whole = {"laptop": [], "board": []}
            for first in firsts:
                clip, samples, front = np.ascontiguousarray(features[first:first + clip_frames], dtype=np.float32), None, {}
                start, frames = first / FRAMES_PER_SECOND, min(clip_frames, total - first)
                if keys_needed(frames, frame_step(data), args.pool) > MAX_KEYS: sys.exit(f"{name}: a clip of {frames} frames needs a larger pool. The board has room for {MAX_KEYS} attention keys.")

                # With the board's front end, the clip's audio is cut out the same way and the laptop's build of
                # it computes the spectrogram, only the frames the model reads with board_read.
                if args.features != "recording":
                    samples = board_audio(music, total)[first * HOP:(first + frames) * HOP]
                    clip, front["laptop_frontend_ms"] = features_on_laptop(frontend, samples, folder, frame_step(data) if args.features == "board_read" else 1)

                # Step 3: the laptop, then the board
                laptop_chords, laptop_network_ms, laptop_decoder_ms, laptop_prints = run_on_laptop(runner, data, clip, args.pool, args.attention, folder, args.shifts, args.tuning)
                port, board, sending_s, exchange_s = run_on_board_patiently(port, clip, args.pool, args.attention, samples, args.shifts, args.tuning, args.features)
                memory = {}
                if args.memory:
                    for line in exchange(port, b"tinychord:memory", 120)[0]:
                        if line.startswith("memory "): memory[f"memory_{line.split()[1]}_bytes"] = int(line.split()[2])

                # Step 4: compare the two answers frame by frame. The spectrogram's fingerprints say whether the
                # board ran on the same spectrogram as the laptop: a sent one arrived unchanged, or its front end
                # computed the same numbers. A board that kept only the frames the model reads prints the
                # fingerprint of those.
                answers = {"laptop": per_frame(laptop_chords, frames), "board": per_frame(board["chords"], frames)}
                same = sum(a == b for a, b in zip(answers["laptop"], answers["board"]))
                compared = np.ascontiguousarray(clip[::frame_step(data)]) if args.features in FRONT_END else clip
                if board.get("stream"):  # firmware/chordformer_256k: the frames read as the network's stream, the bins it reads and 4 zeros
                    compared = np.pad(compared[:, FIRST_BIN:FIRST_BIN + 252], ((0, 0), (0, 4))).astype(np.float32)
                intact = board["fingerprint"] == fingerprint(compared.tobytes())
                differs = first_difference(laptop_prints, board["prints"])
                if samples is not None: front.update(board_frontend_ms=board["frontend_ms"], audio_intact=int(board["audio_fingerprint"] == fingerprint(samples.tobytes())))
                if samples is not None and "frontend_parts_ms" in board:
                    front.update(zip(("board_frontend_halving_ms", "board_frontend_frames_ms", "board_frontend_fft_ms"), board["frontend_parts_ms"]))
                if args.tuning: front["board_tuning_bins"] = board["tuning"]

                # Step 5: score both against the reference, in the recording's own time (retuned sound runs
                # `stretch` times faster than the recording)
                reference = crop(read_lab(reference_of(args.dataset, name)), start * stretch, (start + frames / FRAMES_PER_SECOND) * stretch)
                row = {"recording": name, "start_s": start, "frames": frames, "features_intact": int(intact), "same_frames": same, "numbers_first_differ": differs,
                       "laptop_network_ms": laptop_network_ms, "laptop_decoder_ms": laptop_decoder_ms,
                       **{f"board_{key}": board[key] for key in ["network_ms", "feed_forward_ms", "convolution_ms", "attention_ms", "output_ms", "decoder_ms"]},
                       "board_sending_s": sending_s, "board_exchange_s": exchange_s, **front, **memory}
                for machine, names in answers.items():
                    chords = [(begin * stretch, end * stretch, label) for begin, end, label in from_frames(names, start)]
                    if not args.whole: write_lab(chords, out_dir / f"{name}.{machine}.lab")
                    whole[machine] += names
                    result = score(reference, chords) if reference else {}
                    for rule in SHOWN: row[f"{machine}_{rule}"] = result.get(rule, float("nan"))
                rows.append(row)
                save_rows(rows, results, kept)
                print(f"{name:{wide}s}{start:9.1f}{frames:8d}{laptop_network_ms / 1000:10.3f}{board['network_ms'] / 1000:9.2f}{board['network_ms'] / laptop_network_ms:8.0f}"
                      f"{f'{same} of {frames}':>14s}{'intact' if intact else 'CHANGED':>13s}  {differs}", flush=True)

            # Step 6: with --whole, a recording's chords from all its clips, one file for each machine. The
            # board's is written last: it marks the recording as finished.
            if args.whole:
                for machine, names in whole.items(): write_lab(from_frames(names, 0.0), out_dir / f"{name}.{machine}.lab")

    # Step 7: print the totals, over the rows of this run and of the run it went on from
    rows = read_rows(results)
    total, audio_s = int(sum(row["frames"] for row in rows)), sum(row["frames"] for row in rows) / FRAMES_PER_SECOND
    laptop_s, board_s = sum(row["laptop_network_ms"] for row in rows) / 1000, sum(row["board_network_ms"] for row in rows) / 1000
    print(f"\n{len(rows)} clips, {audio_s:.0f} s of audio, saved to {results.relative_to(REPO)}")
    print(f"same chord on the board and the laptop: {int(sum(row['same_frames'] for row in rows))} of {total} frames")
    print(f"network time: laptop {laptop_s:.2f} s ({laptop_s / audio_s:.3f} times audio length), board {board_s:.1f} s ({board_s / audio_s:.2f} times audio length), board {board_s / laptop_s:.0f} times slower")
    if args.features != "recording":
        laptop_s, board_s = sum(row["laptop_frontend_ms"] for row in rows) / 1000, sum(row["board_frontend_ms"] for row in rows) / 1000
        print(f"front end time: laptop {laptop_s:.3f} s ({laptop_s / audio_s:.4f} times audio length), board {board_s:.1f} s ({board_s / audio_s:.3f} times audio length), board {board_s / laptop_s:.0f} times slower")
        print(f"the board's front end computed the laptop's spectrogram, bit for bit, on {int(sum(row['features_intact'] for row in rows))} of {len(rows)} clips. The audio arrived unchanged on {int(sum(row['audio_intact'] for row in rows))}.")
        if "board_frontend_halving_ms" in rows[0]:
            part = lambda key: sum(row[key] for row in rows) / 1000 / audio_s
            halving, frames, fft, whole = part("board_frontend_halving_ms"), part("board_frontend_frames_ms"), part("board_frontend_fft_ms"), part("board_frontend_ms")
            print(f"front end by part, board s per second of audio: halving filters {halving:.4f}, frames' bins {frames:.4f} (FFTs {fft:.4f}, the rest {frames - fft:.4f}), "
                  f"each sample's own work {whole - halving - frames:.4f}; in all {whole:.4f}")
    if args.memory:
        print("the most each buffer reached on any of these clips, in bytes:")
        for key in [key for key in rows[0] if key.startswith("memory_")]:
            print(f"  {key[len('memory_'):-len('_bytes')]:10s}{int(max(row[key] for row in rows)):>12,d}")
    print("accuracy on these clips against the reference, mean over clips (%):")
    print(f"  {'':8s}" + "".join(f"{rule:>16s}" for rule in SHOWN))
    for machine in ("laptop", "board"):
        print(f"  {machine:8s}" + "".join(f"{100 * np.nanmean([row[f'{machine}_{rule}'] for row in rows]):16.2f}" for rule in SHOWN))

    # Step 8: with --whole, score every finished recording as a whole, the way tools/score/evaluate.py does
    if args.whole:
        from scorer import RULES
        names = [name for name, _ in chosen if (out_dir / f"{name}.board.lab").exists()]
        scored = {machine: [score(read_lab(reference_of(args.dataset, name)), read_lab(out_dir / f"{name}.{machine}.lab")) for name in names] for machine in ("laptop", "board")}
        recordings_file = results.with_name(f"{kind}_{setting}_recordings.csv")
        recordings_file.write_text(",".join(["recording", "version"] + list(RULES)) + "\n" + "".join(",".join([name, machine] + [f"{result[rule]:.6f}" for rule in RULES]) + "\n" for machine, results_of in scored.items() for name, result in zip(names, results_of)))
        print(f"accuracy on {len(names)} whole recordings of {len(chosen)}, mean over recordings (%), saved to {recordings_file.relative_to(REPO)}:")
        print(f"  {'':8s}" + "".join(f"{rule:>16s}" for rule in SHOWN))
        for machine, results_of in scored.items():
            print(f"  {machine:8s}" + "".join(f"{100 * np.nanmean([result[rule] for result in results_of]):16.2f}" for rule in SHOWN))
