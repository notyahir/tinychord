"""Play real clips into the Daisy through a cable and compare what it hears with what the laptop computes.

  $PY -I tools/board/cable_check.py guitarset_comp

Run from the repo root, with the board plugged in and running firmware/chordformer and a cable from the
laptop's headphone jack to the Pod's line input. ffmpeg plays each clip; the board records it, prints its
chords and sends back the 16-bit samples it kept. The board's code built for the laptop
(tools/laptop/audio_features.cpp and tools/laptop/run_clips.cpp) gives three more answers per clip:
  file    from the clip's own samples, at the level they are played
  placed  from the same samples put where the recording has them, at the level they arrived and stretched by
          the difference between the two machines' sample clocks: what a perfect cable gives
  heard   from the board's recording: this must equal the board's answer number for number
Board against heard shows that the board computes what the laptop computes. Board against placed shows what
the cable, the two converters and the noise changed. All are scored with the thesis repo's scorer, which is
only read. Rows go to eval/results/<dataset>/cable_check_<setting>.csv; the chords and the board's recording
(<recording>.heard.flac) go to eval/cable_check/<dataset>/<setting>/.

Options:
  --clips N              default 6 recordings, spread across the dataset; --recording NAME ... names them
  --clip-seconds S       default 40
  --pool P               default 4: how many frames read share one attention key. The board uses 4: with a
                         model that reads every 4th frame, one key per 0.37 s of sound.
  --attention float 16   default 16
  --model NAME           default full: the model that is on the board
  --output NAME          default "External Headphones": the output ffmpeg plays to. Set its volume by hand:
                         the tool reports the level that arrives, and a full-scale sample must arrive below 1.
  --peak X               default 0.9: each clip is played with its loudest sample at this share of full scale
  --shifts N             default 1: runs of the network on each clip, on the input slid by semitones
  --tuning               the input follows each clip's tuning (TuningOf in firmware/common/frontend.h)
"""
import argparse
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True  # leave the thesis repo and the model folder untouched
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # tools/, for its other folders: -I leaves it off the path

import numpy as np

from board.board_check import (FRAMES_PER_SECOND, MAX_CLIP_FRAMES, MAX_FRAMES, MAX_KEYS, SHOWN, asked_for, audio_from_board, crop, exchange, features_on_laptop, fingerprint,
                         first_difference, from_frames, keys_needed, open_board, per_frame, read_answer, run_on_laptop, save_rows)
from score.evaluate import DATASETS, HOP, REPO, SAMPLE_RATE, board_audio, build_frontend, build_runner, data_of, features_of, frame_step, frames_in, read_lab, recordings_of, reference_of, setting_name, write_lab

LEAD_SECONDS = 0.5   # silence played before the clip, so that the board is already recording when the clip begins
EXTRA_SECONDS = 1.5  # how much longer than the clip the board records, to cover that silence and the player's start
PLAY_RATE = 48000    # samples a second the laptop's outputs take
ANSWERS = ["file", "placed", "board"]  # the answers that are scored


# The number ffmpeg gives one of the laptop's sound outputs, found by its name. The numbers change whenever a
# sound device comes or goes, so the number is looked up again before every clip.
def output_number(name):
    listing = subprocess.run(["ffmpeg", "-hide_banner", "-f", "lavfi", "-i", "anullsrc", "-t", "0.01", "-f", "audiotoolbox", "-list_devices", "true", "-"],
                             capture_output=True, text=True).stderr
    found = dict((label.strip(), int(number)) for number, label in re.findall(r"\] \[(\d+)\]\s+(.*), ", listing))
    if name not in found: sys.exit(f"the laptop has no sound output named {name}. It has: {', '.join(found)}")
    return found[name]


# Starts playing a clip (22,050 samples a second, between -1 and 1) out of the named output, after a short
# silence. The clip is brought to the output's 48,000 samples a second here, so that ffmpeg only hands the
# samples over.
def start_playing(clip, output, folder):
    import soundfile
    from scipy.signal import resample_poly
    sound = np.concatenate([np.zeros(int(LEAD_SECONDS * PLAY_RATE)), np.clip(resample_poly(clip, 320, 147), -1.0, 1.0), np.zeros(PLAY_RATE)])
    path = Path(folder) / "played.wav"
    soundfile.write(path, np.stack([sound, sound], axis=1), PLAY_RATE, subtype="PCM_24")
    return subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-f", "audiotoolbox", "-audio_device_index", str(output_number(output)), "-"], stdin=subprocess.DEVNULL)


# How alike a piece of sound and each stretch of a longer window are, for every place the piece can sit in the
# window: 1 is the same sound at any size, -1 the same sound upside down, 0 unrelated.
def likeness_along(window, piece):
    size = 1 << (len(window) + len(piece) - 1).bit_length()
    products = np.fft.irfft(np.fft.rfft(window, size) * np.conj(np.fft.rfft(piece, size)), size)[:len(window) - len(piece) + 1]
    squares = np.concatenate([[0.0], np.cumsum(np.square(window))])
    return products / np.sqrt(np.maximum((squares[len(piece):] - squares[:-len(piece)]) * (piece @ piece), 1e-20))


# Where each piece of a clip sits in a recording of it. The piece that begins at sample `first` of the clip is
# looked for from `earliest(first)` on, over `room` places. Quiet pieces are left out. Returns, for each piece
# found, the clip's sample at its middle, where the clip would begin for the piece to sit there, and how alike
# the two are.
def places_of(heard, played, length, earliest, room):
    middles, places, likeness = [], [], []
    for first in range(0, len(played) - length + 1, length):
        piece, window_start = played[first:first + length], max(0, earliest(first))
        window = heard[window_start:earliest(first) + room + length]
        if len(window) < length or rms(piece) < 0.1 * rms(played): continue
        alike = np.abs(likeness_along(window, piece))
        middles.append(first + length / 2)
        places.append(window_start + int(np.argmax(alike)) - first)
        likeness.append(float(alike.max()))
    return np.array(middles), np.array(places), np.array(likeness)


# Finds a played clip in a recording of it. Returns None if it is not there in one piece. Otherwise returns
# the sample of the recording where the clip begins, how much faster the recorder's sample clock ran than the
# player's (the two are separate crystals, so the clip arrives a little stretched or squeezed), how much
# larger or smaller it arrived (negative if upside down), and the clip as the recorder should have it:
# stretched that much, at that size.
def find_clip(heard, played):
    from scipy.signal import resample

    # Step 1: roughly, with two-second pieces looked for wherever the player's start and the clocks could have
    # put them. Music repeats, so a piece can match a beat away: the line through the places is drawn through
    # medians, which a few such pieces do not move.
    slack = SAMPLE_RATE // 25
    middles, places, likeness = places_of(heard, played, 2 * SAMPLE_RATE, lambda first: first - slack, int(EXTRA_SECONDS * SAMPLE_RATE) + 2 * slack)
    middles, places = middles[likeness > 0.5], places[likeness > 0.5]
    if len(places) < 3: return None
    one, other = np.triu_indices(len(middles), 1)
    slope = np.median((places[other] - places[one]) / (middles[other] - middles[one]))
    begins = np.median(places - slope * middles)

    # Step 2: finely, with half-second pieces looked for within a millisecond of that line. The clip arrived
    # in one piece if nearly all of them are there, within three samples of one straight line.
    reach = SAMPLE_RATE // 1000
    middles, places, likeness = places_of(heard, played, SAMPLE_RATE // 2, lambda first: int(round(begins + slope * first)) + first - reach, 2 * reach)
    there = likeness > 0.8
    if there.sum() < 3: return None
    slope, begins = np.polyfit(middles[there], places[there], 1)
    if np.mean(there & (np.abs(places - begins - slope * middles) <= 3)) < 0.9: return None
    begins = int(round(begins))

    # Step 3: the clip stretched by the clock difference, cut to what the recording holds, at the size that
    # fits the recording best
    stretched = resample(played, int(round(len(played) * (1 + slope))))[:len(heard) - begins]
    level = float(heard[begins:begins + len(stretched)] @ stretched / (stretched @ stretched))
    return begins, slope, level, level * stretched


# The root-mean-square size of some samples.
def rms(samples):
    return float(np.sqrt(np.mean(np.square(samples)))) if len(samples) else float("nan")


if __name__ == "__main__":
    from scorer import score  # the thesis repo's: scoring a dataset needs it, importing this file does not
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--clips", type=int, default=6)
    parser.add_argument("--clip-seconds", type=float, default=40.0)
    parser.add_argument("--pool", type=int, default=4)
    parser.add_argument("--recording", nargs="+")
    parser.add_argument("--model", default="full")
    parser.add_argument("--attention", choices=["float", "16"], default="16")
    parser.add_argument("--output", default="External Headphones")
    parser.add_argument("--peak", type=float, default=0.9)
    parser.add_argument("--shifts", type=int, default=1)
    parser.add_argument("--tuning", action="store_true")
    args = parser.parse_args()
    setting = setting_name(args.clip_seconds, 0, args.pool, "board", args.attention, args.shifts, "on" if args.tuning else "off") + ("" if args.model == "full" else f"_{args.model}")
    data = data_of("board" if args.model == "full" else f"board_{args.model}")
    if not data.exists(): sys.exit(f"{data.relative_to(REPO)} does not exist")

    # Step 1: pick recordings spread evenly through the dataset
    recordings = recordings_of(args.dataset)
    chosen = [recordings[i * len(recordings) // args.clips] for i in range(args.clips)]
    if args.recording: chosen = [(name, audio) for name, audio in recordings if name in args.recording]
    clip_frames = frames_in(args.clip_seconds)
    out_dir = REPO / "eval/cable_check" / args.dataset / setting
    out_dir.mkdir(parents=True, exist_ok=True)
    results = REPO / "eval/results" / args.dataset / f"cable_check_{setting}.csv"
    results.parent.mkdir(parents=True, exist_ok=True)
    output_number(args.output)  # stops here if the laptop has no such output
    port = open_board()
    asked = asked_for(args.pool, args.attention, args.shifts, args.tuning)

    rows, wide = [], max(len(name) for name, _ in chosen) + 2
    with tempfile.TemporaryDirectory() as folder:
        import soundfile
        runner, frontend = build_runner(folder), build_frontend(folder)
        print(f"{'recording':{wide}s}{'frames':>7s}{'starts s':>9s}{'level':>7s}{'peak':>6s}{'noise dB':>9s}{'clock ppm':>10s}{'spectrogram dB':>15s}"
              f"{'board = laptop on its recording':>33s}{'board = perfect cable':>23s}{'maj_or_min file / board':>25s}", flush=True)
        for name, audio_path in chosen:
            # Step 2: the clip in the middle, cut where the dataset evaluation cuts, and played with its
            # loudest sample at the chosen level. The board records a little longer than the clip lasts.
            song, features = features_of(audio_path)
            first = len(features) // 2 // clip_frames * clip_frames
            samples = board_audio(song.music, len(features))[first * HOP:(first + clip_frames) * HOP].astype(np.int32)
            frames, start = len(samples) // HOP, first / FRAMES_PER_SECOND
            played = np.round(samples * (args.peak * 32767 / max(1, np.abs(samples).max()))).astype(np.int16)
            recorded = min(frames + frames_in(EXTRA_SECONDS), MAX_CLIP_FRAMES, MAX_FRAMES * frame_step(data))
            if keys_needed(recorded, frame_step(data), args.pool) > MAX_KEYS: sys.exit(f"{name}: recording {recorded} frames needs a larger pool. The board has room for {MAX_KEYS} attention keys.")

            # Step 3: the laptop's answer from the file
            file_features, _ = features_on_laptop(frontend, played, folder)
            file_chords = run_on_laptop(runner, data, file_features, args.pool, args.attention, folder, args.shifts, args.tuning)[0]

            # Step 4: play the clip while the board records, fetch what the board kept, and find the clip in
            # it. A try is repeated if the player could not open the output or if the clip did not arrive in
            # one piece.
            tries, found = 0, None
            while found is None:
                player = start_playing(played / 32768.0, args.output, folder)
                lines, _, _ = exchange(port, b"tinychord:record" + struct.pack("<II", recorded, asked), patience=4 * recorded / FRAMES_PER_SECOND + 120)
                tries, was_played = tries + 1, player.wait() == 0
                if was_played:
                    board = read_answer(lines)
                    told = next(line for line in lines if line.startswith("recorded")).split()
                    heard = audio_from_board(port)
                    if len(heard) != recorded * HOP or fingerprint(heard.tobytes()) != board["audio_fingerprint"]: sys.exit(f"{name}: the board's recording changed on its way back")
                    soundfile.write(out_dir / f"{name}.heard.flac", heard, SAMPLE_RATE, subtype="PCM_16")
                    found = find_clip(heard / 32768.0, played / 32768.0)
                if found is None:
                    problem = "the clip is not in the board's recording in one piece" if was_played else f"the player could not open {args.output}"
                    if tries == 3: sys.exit(f"{name}: {problem}, {tries} times. Is the cable in, and is the volume of {args.output} up?")
                    print(f"{name}: {problem}. Playing it again.", flush=True)

            # Step 5: what a perfect cable would have recorded: the clip's own samples at the place and the
            # level they arrived, with silence around them
            lag, faster, level, arrived = found
            inside = len(arrived)
            placed = np.zeros(len(heard), dtype=np.int16)
            placed[lag:lag + inside] = np.clip(np.round(32768.0 * arrived), -32768, 32767)

            # Step 6: the laptop's answers from the board's recording and from the placed clip
            heard_features, _ = features_on_laptop(frontend, heard, folder)
            heard_chords, _, _, heard_prints = run_on_laptop(runner, data, heard_features, args.pool, args.attention, folder, args.shifts, args.tuning)
            placed_features, _ = features_on_laptop(frontend, placed, folder)
            placed_chords = run_on_laptop(runner, data, placed_features, args.pool, args.attention, folder, args.shifts, args.tuning)[0]

            # Step 7: compare frame by frame. The frames that count against the perfect cable are the ones
            # that begin inside the clip.
            names = {"board": per_frame(board["chords"], recorded), "heard": per_frame(heard_chords, recorded), "placed": per_frame(placed_chords, recorded)}
            clip_frames_heard = [frame for frame in range(recorded) if lag <= frame * HOP < lag + inside]
            same_numbers = board["fingerprint"] == fingerprint(heard_features.tobytes()) and first_difference(heard_prints, board["prints"]) == "nowhere"
            same_heard = sum(a == b for a, b in zip(names["board"], names["heard"]))
            same_placed = sum(names["board"][frame] == names["placed"][frame] for frame in clip_frames_heard)
            feature_gap = float(np.mean(np.abs(heard_features[clip_frames_heard] - placed_features[clip_frames_heard])))
            quiet = heard[:max(0, lag - SAMPLE_RATE // 20)] / 32768.0
            noise_db = 20 * np.log10(rms(quiet - quiet.mean()) / rms(heard[lag:lag + inside] / 32768.0)) if len(quiet) > SAMPLE_RATE // 20 else float("nan")

            # Step 8: score against the reference, in the recording's own time, over the part of the clip the
            # board recorded. A time in the board's recording is turned back into the clip's own time: the
            # clip began at lag_s and ran `faster` slow.
            lag_s, end = lag / SAMPLE_RATE, start + inside / (1 + faster) / SAMPLE_RATE
            reference = crop(read_lab(reference_of(args.dataset, name)), start, end)
            answers = {"file": crop(from_frames(per_frame(file_chords, frames), start), start, end)}
            for answer in ("placed", "board"):
                answers[answer] = crop([((s - lag_s) / (1 + faster) + start, (e - lag_s) / (1 + faster) + start, label) for s, e, label in from_frames(names[answer], 0.0)], start, end)
            row = {"recording": name, "start_s": start, "frames": frames, "recorded_frames": recorded, "clip_starts_s": lag_s, "level": level, "loudest_sample": float(told[8]),
                   "most_waiting": int(told[14]), "noise_db": noise_db, "clock_ppm": 1e6 * faster, "features_db": feature_gap,
                   "same_numbers": int(same_numbers), "same_frames_heard": same_heard, "clip_frames": len(clip_frames_heard), "same_frames_placed": same_placed,
                   "board_frontend_ms": board["frontend_ms"], "board_network_ms": board["network_ms"], "board_decoder_ms": board["decoder_ms"]}
            for answer in ANSWERS:
                write_lab(answers[answer], out_dir / f"{name}.{answer}.lab")
                result = score(reference, answers[answer]) if reference else {}
                for rule in SHOWN: row[f"{answer}_{rule}"] = result.get(rule, float("nan"))
            rows.append(row)
            save_rows(rows, results)
            print(f"{name:{wide}s}{frames:7d}{lag_s:9.3f}{level:7.3f}{row['loudest_sample']:6.2f}{noise_db:9.1f}{row['clock_ppm']:+10.1f}{feature_gap:15.2f}"
                  f"{f'{same_heard} of {recorded}' + ('' if same_numbers else ' NUMBERS DIFFER'):>33s}{f'{same_placed} of {len(clip_frames_heard)}':>23s}"
                  f"{100 * row['file_maj_or_min']:17.1f} /{100 * row['board_maj_or_min']:6.1f}", flush=True)

    # Step 9: print the totals
    def mean(key): return float(np.nanmean([row[key] for row in rows]))
    audio_s = sum(row["recorded_frames"] for row in rows) / FRAMES_PER_SECOND
    heard_frames, clip_frames_all = sum(row["recorded_frames"] for row in rows), sum(row["clip_frames"] for row in rows)
    print(f"\n{len(rows)} clips, {audio_s:.0f} s recorded, saved to {results.relative_to(REPO)}")
    print(f"the clip arrived at {mean('level'):.3f} of its played size, loudest sample {max(row['loudest_sample'] for row in rows):.2f} of 1. "
          f"Noise before the clip: {mean('noise_db'):.1f} dB against the clip. The board's sample clock ran {mean('clock_ppm'):+.0f} parts in a million against the laptop's.")
    print(f"board against the laptop on the board's own recording: every number the same on {sum(row['same_numbers'] for row in rows)} of {len(rows)} clips, "
          f"same chord on {sum(row['same_frames_heard'] for row in rows)} of {heard_frames} frames")
    print(f"board against the clip through a perfect cable: spectrograms {mean('features_db'):.2f} dB apart on average, "
          f"same chord on {sum(row['same_frames_placed'] for row in rows)} of {clip_frames_all} frames ({100 * sum(row['same_frames_placed'] for row in rows) / clip_frames_all:.1f}%)")
    print(f"board time after the recording: front end {sum(row['board_frontend_ms'] for row in rows) / 1000 / audio_s:.3f} times audio length, "
          f"network {sum(row['board_network_ms'] for row in rows) / 1000 / audio_s:.3f}")
    print("accuracy on these clips against the reference, mean over clips (%):")
    print(f"  {'':34s}" + "".join(f"{rule:>16s}" for rule in SHOWN))
    for answer, label in (("file", "laptop, from the file"), ("placed", "laptop, through a perfect cable"), ("board", "board, through the real cable")):
        print(f"  {label:34s}" + "".join(f"{100 * mean(f'{answer}_{rule}'):16.2f}" for rule in SHOWN))
    # The board against the perfect cable shows what the real cable and the converters cost. Against the file,
    # the difference also holds what moving the clip to another place in a recording does to the answer.
    for other, label in (("placed", "board minus perfect cable, paired"), ("file", "board minus file, paired")):
        gaps = [100 * np.array([row[f"board_{rule}"] - row[f"{other}_{rule}"] for row in rows]) for rule in SHOWN]
        if len(rows) > 1: print(f"  {label:34s}" + "".join(f"{f'{np.nanmean(gap):+.2f} +- {np.nanstd(gap, ddof=1) / np.sqrt(len(gap)):.2f}':>16s}" for gap in gaps))
