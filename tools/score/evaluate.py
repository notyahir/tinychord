"""Score the board's chord recognizer on a whole dataset, next to the versions it descends from.

  $PY -I tools/score/evaluate.py jsir

Run from the repo root. -I keeps Python from loading code out of a downloaded data folder. Predictions:
eval/predictions/<dataset>/<setting>/<version>/<recording>.lab. Scores: eval/results/<dataset>/<setting>.csv.
Recordings already predicted are skipped. The thesis repo gives the scoring rules and the jazz audio and
labels and is never written to; its own predictions are scored as five_folds_whole. The datasets:
  jsir                   210 jazz recordings. The test set: choose nothing by looking at it.
  ireal                  40 rendered jazz tunes, for choosing settings
  ireal_fit, ireal_held  every other tune of ireal. tools/make_models/prune.py measures on ireal_fit: judge on ireal_held.
  guitarset_comp         GuitarSet's 180 accompaniment takes, one acoustic guitar, against the lead sheet
  guitarset_solo         its 180 solo takes, against the accompaniment's lead sheet, which is not in the audio
  guitarset_comp_played  guitarset_comp's predictions, against the chords worked out from the notes played
  osu2017                139 pop, anime and game songs from osu!. A model distilled with --pop N heard the first N
                         (tools/make_models/distill.py), so score it on the others; no other model was trained on any

Options. Several values can be given to most, and every combination is run. From --pool on: board's code only.
  --versions V ...         default all three of VERSIONS below; with nothing after it, only the --models
  --models NAME ...        the board's code also runs models/NAME/data.bin, kept as version board_NAME
  --limit N                only the first N recordings
  --jobs J                 default 8: recordings worked on at a time
  --clip-seconds S ...     default 20: the clip length. Only the network sees clips.
  --margin-seconds M ...   default 0: audio the network sees around each clip, whose scores are thrown away
  --pool P ...             default 1: how many frames read share one attention key. The board uses 4: with a
                           model that reads every 4th frame, one key per 0.37 s of sound.
  --features F ...         default recording: what the spectrogram is computed from (FEATURES below)
  --attention float 16     default float; 16 computes attention's products on 16-bit whole numbers
  --shifts N ...           default 1: runs per clip, on the input slid by 0, -1, +1, ... semitones, averaged
  --tuning off on          default off; on lets the input follow each clip's tuning
  --decode recording clip  default recording: the decoder runs over the whole recording, or clip by clip
"""
import argparse
import csv
import struct
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True  # leave the thesis repo and the model folder untouched
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # tools/, for its other folders: -I leaves it off the path

import numpy as np

from paths import RELEASED, REPO, SOURCE, THESIS

GUITARSET_AUDIO = REPO / "data/guitarset/audio_mono-pickup_mix"
DATASETS = ["ireal", "ireal_fit", "ireal_held", "jsir", "guitarset_comp", "guitarset_solo", "guitarset_comp_played", "osu2017"]
SHARED = {"ireal_fit": "ireal", "ireal_held": "ireal", "guitarset_comp_played": "guitarset_comp"}  # datasets that score another dataset's predictions
SAMPLE_RATE, HOP = 22050, 512
FIRST_BIN, NUM_BINS, ALL_BINS = 18, 252, 288  # the model reads 252 of the CQT's 288 bins, from bin 18. Feature files hold all 288.
# The versions, each a step closer to what runs on the board:
#   five_folds_clips  the five released copies averaged, on clips (PyTorch)
#   one_fold_clips    the first released copy alone, on clips (PyTorch)
#   board             the first released copy with 8-bit weights, by the board's own C++ code (tools/laptop/run_clips.cpp)
# Plain board is models/full. board_NAME is the same code on models/NAME/data.bin.
VERSIONS = ["five_folds_clips", "one_fold_clips", "board"]
# What the spectrogram is computed from:
#   recording          the whole recording at once, as the thesis repo does: its tuning is estimated and its
#                      loudest value is the 0 dB mark. A board that hears one clip at a time cannot do this.
#   recording_untuned  the same without the tuning estimate
#   clip               each clip by itself: its own tuning estimate and loudest value, silence beyond its ends
#   clip_untuned       each clip by itself, without the tuning estimate
#   board              each clip by itself, by the board's own front end (firmware/common/frontend.h, run on
#                      the laptop by tools/laptop/audio_features.cpp) from 16-bit audio. It makes no tuning estimate.
#   board_read         the same, computing only the frames the model reads: every 4th for a model that reads
#                      every 4th frame. The clip's loudest value is then the loudest of those frames.
#   codec              the same from audio at 48,000 samples a second, the rate of the board's codec, which
#                      the board's resampler first brings to 22,050. librosa makes the 48,000 Hz audio.
FEATURES = ["recording", "recording_untuned", "clip", "clip_untuned", "board", "board_read", "codec"]
PER_CLIP = ["clip", "clip_untuned", "board", "board_read", "codec"]  # the ones that compute every clip by itself
CODEC_RATE = 48000  # samples a second from the board's codec
FOLDS = {"five_folds_clips": 5, "one_fold_clips": 1}  # how many of the released copies each PyTorch version averages

sys.path.insert(0, str(THESIS))
sys.path.insert(0, str(SOURCE))

worker = SimpleNamespace()  # what each worker process keeps between recordings


# Lists (name, audio file) for every recording of a dataset that has a reference. The jazz ones are found the
# way the thesis repo's predict.py finds them. A GuitarSet take is named like 00_BN1-129-Eb_comp, and its
# audio adds _mix.wav.
def recordings_of(dataset):
    if dataset.startswith("ireal"): found = [(xml.parent.name, xml.with_suffix(".wav")) for xml in sorted((THESIS / "data/iRealPro").glob("*/*.musicxml"))]
    if dataset == "jsir": found = [(flac.stem, flac) for flac in sorted((THESIS / "data/JSIR/audio").glob("*.flac"))]
    if dataset.startswith("guitarset"): found = [(wav.name[:-len("_mix.wav")], wav) for wav in sorted(GUITARSET_AUDIO.glob(f"*_{dataset.split('_')[1]}_mix.wav"))]
    if dataset == "osu2017": found = [(mp3.stem, mp3) for mp3 in sorted((THESIS / "data/osu2017/music").glob("*.mp3"))]
    found = [(name, audio) for name, audio in found if reference_of(dataset, name).exists()]
    return found[0::2] if dataset == "ireal_fit" else found[1::2] if dataset == "ireal_held" else found


# The file with a recording's reference chords. The jazz ones are in the thesis repo.
# tools/score/guitarset_labels.py writes GuitarSet's two kinds.
def reference_of(dataset, name):
    if dataset.startswith("guitarset"): return REPO / "labels" / ("guitarset_played" if dataset.endswith("_played") else "guitarset_leadsheet") / f"{name}.lab"
    return THESIS / "labels" / SHARED.get(dataset, dataset) / f"{name}.lab"


# The folder a dataset's predictions are kept in. Some datasets have none of their own and score another's.
def predictions_of(dataset):
    return REPO / "eval/predictions" / SHARED.get(dataset, dataset)


# The model file the board's code reads for a version: board is the whole model, board_NAME is models/NAME.
def data_of(version):
    return REPO / "models" / ("full" if version == "board" else version[len("board_"):]) / "data.bin"


# The step between the frames a model reads: 1, or the N of a model made with tools/make_models/prune.py --every N.
def frame_step(data):
    with open(data, "rb") as file: header = file.read(24)
    return struct.unpack("<I", header[20:24])[0] if header[:4] == b"TCD2" else 1


# The number of frames in a length of audio.
def frames_in(seconds):
    return round(seconds * SAMPLE_RATE / HOP)


# The folder name for one setting, such as clips_20s, clips_10s_margin_2.5s, clips_40s_pool_4 or
# clips_40s_pool_8_features_clip_attention_16_shifts_3_tuned.
def setting_name(clip_seconds, margin_seconds=0, pool=1, features="recording", attention="float", shifts=1, tuning="off", decode="recording"):
    return (f"clips_{clip_seconds:g}s" + (f"_margin_{margin_seconds:g}s" if margin_seconds else "") + (f"_pool_{pool}" if pool > 1 else "")
            + (f"_features_{features}" if features != "recording" else "") + (f"_attention_{attention}" if attention != "float" else "")
            + (f"_shifts_{shifts}" if shifts > 1 else "") + ("_tuned" if tuning == "on" else "") + ("_decode_clip" if decode == "clip" else ""))


# Loads the decoder, and the released copies the chosen versions need, once per worker process.
def start_worker(runner, frontend, settings, versions, out_dir):
    import torch
    from confor_head16 import ChordNet
    from extractors.xhmm_ismir import XHMMDecoder
    torch.set_num_threads(1)
    worker.torch, worker.runner, worker.frontend, worker.settings, worker.versions, worker.out_dir = torch, runner, frontend, settings, versions, out_dir
    worker.models = []
    folds = max([FOLDS[version] for version in versions if version in FOLDS], default=0)
    for checkpoint in sorted((RELEASED / "checkpoints/chordformer").glob("*.sdict"))[:folds]:
        model = ChordNet(None)
        model.use_gpu = model.use_data_parallel = False
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["net"])
        worker.models.append(model.eval())
    worker.decoder = XHMMDecoder(template_file=str(SOURCE / "data/submission_chord_list.txt"))


# Runs some of the released copies on a recording clip by clip and returns the six probability tables for the
# whole recording. With a margin, they also see that many frames before and after each clip, and only the
# clip's own rows are kept.
def clip_probabilities(models, features, clip_frames, margin_frames):
    tables = [[] for _ in range(6)]
    with worker.torch.inference_mode():
        for first in range(0, len(features), clip_frames):
            start, count = max(0, first - margin_frames), min(clip_frames, len(features) - first)
            window = worker.torch.from_numpy(features[start:first + count + margin_frames])
            runs = [model.inference(window) for model in models]
            for head in range(6): tables[head].append(np.mean([run[head][first - start:first - start + count] for run in runs], axis=0))
    return [np.concatenate(table) for table in tables]


# Writes (start, end, label) rows the way the thesis repo's write_lab does.
def write_lab(rows, path):
    path.write_text("".join(f"{start:.3f}\t{end:.3f}\t{label}\n" for start, end, label in rows))


# Loads a recording and computes its spectrogram for all of it. Returns the audio as the decoder wants it,
# and the spectrogram.
def features_of(audio_path):
    import librosa
    from extractors.cqt import CQTV2
    audio, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    song = SimpleNamespace(music=audio, prop=SimpleNamespace(sr=SAMPLE_RATE, hop_length=HOP))
    return song, CQTV2().extract(song).astype(np.float32)


# ChordFormer's CQTV2 spectrogram for any stretch of audio. tuning=None estimates the tuning from that audio.
def cqt_in_db(audio, tuning):
    import librosa
    cqt = librosa.hybrid_cqt(audio, bins_per_octave=36, fmin=librosa.note_to_hz("F#0"), n_bins=288, tuning=tuning, hop_length=HOP).T
    return librosa.amplitude_to_db(abs(cqt).astype(np.float32), ref=np.max)


# A clip's samples: frame k is centred on sample k * HOP of the clip. Past the recording's end it is silent.
def clip_audio(audio, first_frame, frames):
    samples = audio[first_frame * HOP:(first_frame + frames) * HOP]
    return np.concatenate([samples, np.zeros(frames * HOP - len(samples), dtype=audio.dtype)])


# The audio as the board gets it: 16-bit, cut or padded with silence to a whole number of frames.
def board_audio(audio, frames):
    samples = np.zeros(frames * HOP, dtype=np.int16)
    count = min(len(audio), len(samples))
    samples[:count] = np.clip(np.round(audio[:count] * 32768.0), -32768, 32767)
    return samples


# A recording as the board's codec would deliver it: 16-bit at 48,000 samples a second, cut or padded with
# silence to what the board's resampler needs for a whole number of frames.
def codec_audio(audio_path, frames):
    import librosa
    audio, _ = librosa.load(str(audio_path), sr=CODEC_RATE, mono=True)
    samples = np.zeros(-(-frames * HOP * CODEC_RATE // SAMPLE_RATE) + 32, dtype=np.int16)
    count = min(len(audio), len(samples))
    samples[:count] = np.clip(np.round(audio[:count] * 32768.0), -32768, 32767)
    return samples


# The spectrogram of a whole recording under one of librosa's --features settings. For the clip settings every clip
# is computed by itself, as a board that hears one clip at a time must, and the results are put end to end.
def features_for(audio, whole, clip_frames, features):
    tuning = 0.0 if features.endswith("untuned") else None
    if features == "recording": return whole
    if features == "recording_untuned": return cqt_in_db(audio, tuning)
    parts = []
    for first in range(0, len(whole), clip_frames):
        frames = min(clip_frames, len(whole) - first)
        parts.append(cqt_in_db(clip_audio(audio, first, frames), tuning)[:frames])
    return np.concatenate(parts)


# Builds the laptop program that runs the board's network and decoder, inside the given folder. Returns its
# path. -ffp-contract=off stops the compiler from merging a multiply and an add into one step that rounds
# once. The firmware is built the same way, so that both machines compute the same numbers.
def build_runner(folder):
    runner = str(Path(folder) / "run_clips")
    subprocess.run(["c++", "-std=c++14", "-O2", "-ffp-contract=off", "-o", runner, str(REPO / "tools/laptop/run_clips.cpp")], check=True)
    return runner


# Builds the laptop program that runs the board's audio front end, the same way. Returns its path.
def build_frontend(folder):
    frontend = str(Path(folder) / "audio_features")
    subprocess.run(["c++", "-std=c++14", "-O2", "-ffp-contract=off", "-o", frontend, str(REPO / "tools/laptop/audio_features.cpp")], check=True)
    return frontend


# Where one version's prediction for one recording goes. A setting is (clip seconds, margin seconds, pool,
# features, attention, shifts, tuning, decode).
def lab_path(out_dir, setting, version, name):
    return out_dir / setting_name(*setting) / version / f"{name}.lab"


# Predicts one recording under every setting and version asked for, and writes one .lab for each.
def predict(recording):
    name, audio_path = recording
    missing = [(setting, version) for setting in worker.settings for version in worker.versions if not lab_path(worker.out_dir, setting, version, name).exists()]
    if not missing: return name

    # Step 1: the spectrogram, computed once for the whole recording
    song, whole = features_of(audio_path)
    with tempfile.TemporaryDirectory() as folder:
        files = {}
        for setting, version in missing:
            clip_frames, margin_frames, out = frames_in(setting[0]), frames_in(setting[1]), lab_path(worker.out_dir, setting, version, name)

            # Step 2: PyTorch, with the original decoder over the whole recording
            if version in FOLDS:
                rows = worker.decoder.decode_to_chordlab(song, clip_probabilities(worker.models[:FOLDS[version]], whole, clip_frames, margin_frames), False)
                write_lab([(float(s), float(e), label) for s, e, label in rows], out)
                continue

            # Step 3: the board's code. It reads all 288 bins of every frame, as raw floats, from a file that
            # settings with the same spectrogram share, and picks the model's 252 itself. With board_read the
            # front end computes only the frames this version's model reads.
            kind = (setting[3], clip_frames if setting[3] in PER_CLIP else 0, frame_step(data_of(version)) if setting[3] == "board_read" else 1)
            if kind not in files:
                files[kind], audio_file = Path(folder) / f"{len(files)}.f32", Path(folder) / "audio.s16"
                if setting[3] in ("board", "board_read", "codec"):
                    (codec_audio(audio_path, len(whole)) if setting[3] == "codec" else board_audio(song.music, len(whole))).tofile(audio_file)
                    subprocess.run([worker.frontend, str(audio_file), str(clip_frames), str(files[kind])] + (["codec"] if setting[3] == "codec" else [])
                                   + ([str(kind[2])] if setting[3] == "board_read" else []), check=True, stdout=subprocess.DEVNULL)
                else: np.ascontiguousarray(features_for(song.music, whole, clip_frames, setting[3]), dtype=np.float32).tofile(files[kind])
            subprocess.run([worker.runner, str(data_of(version)), str(files[kind]), str(clip_frames), str(out), str(margin_frames), str(setting[2]), setting[4], str(setting[5]), "1" if setting[6] == "on" else "0", setting[7]], check=True, stdout=subprocess.DEVNULL)
    return name


# Reads a chord file: one "start end label" on each line.
def read_lab(path):
    return [(float(start), float(end), label) for start, end, label in (line.split() for line in Path(path).read_text().splitlines() if line.strip())]


# Scores one folder of predictions with the thesis repo's scorer. Returns one row per recording.
def score_folder(dataset, names, folder):
    from scorer import RULES, score
    rows = []
    for name in names:
        result = score(read_lab(reference_of(dataset, name)), read_lab(folder / f"{name}.lab"))
        rows.append({"recording": name, **{rule: result[rule] for rule in RULES}})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--clip-seconds", type=float, nargs="+", default=[20.0])
    parser.add_argument("--margin-seconds", type=float, nargs="+", default=[0.0])
    parser.add_argument("--pool", type=int, nargs="+", default=[1])
    parser.add_argument("--features", nargs="+", choices=FEATURES, default=["recording"])
    parser.add_argument("--attention", nargs="+", choices=["float", "16"], default=["float"])
    parser.add_argument("--shifts", type=int, nargs="+", default=[1])
    parser.add_argument("--tuning", nargs="+", choices=["off", "on"], default=["off"])
    parser.add_argument("--decode", nargs="+", choices=["recording", "clip"], default=["recording"])
    parser.add_argument("--versions", nargs="*", choices=VERSIONS, default=VERSIONS)
    parser.add_argument("--models", nargs="+", default=[])
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    versions = args.versions + [f"board_{name}" for name in args.models]
    if (max(args.pool) > 1 or args.features != ["recording"] or args.attention != ["float"] or max(args.shifts) > 1 or args.tuning != ["off"] or args.decode != ["recording"]) and any(version in FOLDS for version in versions): parser.error("a pool above 1, --features other than recording, 16-bit attention, shifts, tuning and decoding by clip exist only for the board's code: add --versions board")
    if min(args.shifts) < 1 or max(args.shifts) > 11: parser.error("--shifts takes 1 to 11: the input can be slid by at most 5 semitones each way")
    if max(args.margin_seconds) > 0 and any(features in PER_CLIP for features in args.features): parser.error("a clip that is computed by itself has no margin")
    for version in versions:
        if version not in FOLDS and not data_of(version).exists(): parser.error(f"{data_of(version).relative_to(REPO)} does not exist")

    # Step 1: the recordings that have both audio and a reference, and every setting that was asked for
    recordings = recordings_of(args.dataset)[:args.limit]
    names = [name for name, _ in recordings]
    settings = [(clip, margin, pool, features, attention, shifts, tuning, decode) for clip in args.clip_seconds for margin in args.margin_seconds for pool in args.pool
                for features in args.features for attention in args.attention for shifts in args.shifts for tuning in args.tuning for decode in args.decode]
    out_dir = predictions_of(args.dataset)
    for setting in settings:
        for version in versions: (out_dir / setting_name(*setting) / version).mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as folder:
        # Step 2: build the laptop programs that run the board's code
        runner, frontend = build_runner(folder), build_frontend(folder)

        # Step 3: predict every recording, several at a time
        print(f"{args.dataset}: {len(recordings)} recordings, {', '.join(setting_name(*setting) for setting in settings)}, {args.jobs} at a time", flush=True)
        with Pool(args.jobs, start_worker, (runner, frontend, settings, versions, out_dir)) as workers:
            for done, name in enumerate(workers.imap_unordered(predict, recordings), 1):
                if done % 10 == 0 or done == len(recordings): print(f"  {done} of {len(recordings)} done", flush=True)

    # Step 4: score the thesis repo's whole-recording predictions where it has them, then every version these
    # settings have for all the recordings: the three standard ones first, then the other models
    from scorer import RULES
    thesis_predictions = THESIS / "predictions" / SHARED.get(args.dataset, args.dataset) / "chordformer"
    scored = {"whole": {"five_folds_whole": score_folder(args.dataset, names, thesis_predictions)}} if thesis_predictions.exists() else {}
    for setting in settings:
        folder = out_dir / setting_name(*setting)
        found = sorted((version.name for version in folder.iterdir() if version.is_dir()), key=lambda version: (version not in VERSIONS, VERSIONS.index(version) if version in VERSIONS else version))
        complete = [version for version in found if all((folder / version / f"{name}.lab").exists() for name in names)]
        scored[setting_name(*setting)] = {version: score_folder(args.dataset, names, folder / version) for version in complete}

    # Step 5: save one row per recording and version, one file per setting, and print each version's mean
    results = REPO / "eval/results" / args.dataset
    results.mkdir(parents=True, exist_ok=True)
    print(f"mean over {len(names)} recordings (%), saved to {results.relative_to(REPO)}/")
    print(f"  {'setting':52s}{'version':26s}" + "".join(f"{rule:>15s}" for rule in RULES))
    for setting, versions in scored.items():
        with open(results / f"{setting}.csv", "w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")  # a recording's name with a comma in it goes in quotes
            writer.writerow(["recording", "version"] + list(RULES))
            for version, rows in versions.items():
                for row in rows: writer.writerow([row["recording"], version] + [f"{row[rule]:.6f}" for rule in RULES])
        for version, rows in versions.items():
            print(f"  {setting:52s}{version:26s}" + "".join(f"{100 * np.nanmean([row[rule] for row in rows]):15.2f}" for rule in RULES))
