"""Train one ChordFormer model that reads every N-th frame to answer as the five released copies do together.

  $PY -I tools/make_models/distill.py        from the repo root

No chord labels are used. The five released copies (the teacher) run on recordings at their own frame
rate, 80 s at a time, and their probabilities are averaged. The student, one model with its depthwise kernels
folded for every N-th frame (tools/make_models/prune.py), is trained to give those probabilities from every N-th frame
alone. In training each clip's spectrogram is slid by a random number of whole semitones, with the teacher's
answer turned to match.

It learns from the 20 ireal_fit tunes (the iReal Pro audio and three MIDI renders of each, from the thesis
repo) and every GuitarSet take of players 0 to 3. The 20 ireal_held tunes and the comp takes of GuitarSet
players 4 and 5 are held out, to choose which pass of the training to keep. JSIR, the test set, is never
read: nothing is trained or chosen on it. With --pop N it also learns from the audio of the first N songs of
osu2017, in the order of their file names. Their chord labels are not read.

  --every N    the student reads every N-th frame (default 4)
  --passes P   how many times the training clips are gone through (default 20)
  --rate R     the size of each training step (default 3e-5)
  --device D   mps (the Mac's graphics chip) or cpu; the default is mps if it is there
  --feed-forward P, --convolution P, --heads P
               the student starts smaller, with these shares of its parts removed as tools/make_models/prune.py does
  --bits B     below 8: the student learns with its big matrices rounded to B bits, as the export stores them
  --packed     with --bits 4 or 3: store the weights packed (see tools/make_models/export_model.py)
  --pop N      also learn from the audio of the first N osu2017 songs (the name gets _pop<N>)
  --name NAME  write the student to models/NAME instead of the name below
  The other options are explained by --help.

Writes models/distilled_every<N>, or models/distilled_<name>_every<N> for a smaller student, where <name> is
tools/make_models/prune.py's name for it, with the other settings added. The teacher's answers are kept in
eval/cache/distill_every<N>/ and reused, and the student's own float weights in eval/cache/students/.
"""
import argparse
import copy
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # leave the thesis repo and the model folder untouched
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # tools/, for its other folders: -I leaves it off the path

import numpy as np
import torch

from score.evaluate import FIRST_BIN, HOP, NUM_BINS, RELEASED, REPO, SAMPLE_RATE, THESIS, clip_audio, cqt_in_db, frames_in, recordings_of
from make_models.export_model import FITTED, export, load_model
from make_models.prune import model_name, shrunk_model, with_folded_kernels

HEADS = [73, 13, 4, 4, 3, 3]  # classes in each of the network's six heads: root and triad, bass, seventh, ninth, eleventh, thirteenth
CLIP_SECONDS = 80             # the teacher sees this much at a time, as the board does
SHORTEST_SECONDS = 10         # clips shorter than this are left out
SHIFTS = range(-5, 7)         # semitones a clip's spectrogram is slid by in training: what the released copies were trained with
RENDERS = ["full", "nobass", "pianoonly"]  # the MIDI renders of each iReal tune that are used


# The recordings to learn from and the recordings held out, as (name, audio file) lists. With `pop`, the first
# `pop` songs of osu2017 are learned from too; a model that did must not be scored on those songs.
def recordings(pop=0):
    fit, held = recordings_of("ireal_fit"), recordings_of("ireal_held")
    guitar = recordings_of("guitarset_comp") + recordings_of("guitarset_solo")
    train = fit + recordings_of("osu2017")[:pop] + [(f"{name} {render}", THESIS / "renders/ireal_midi" / render / f"{name}.wav") for name, _ in fit for render in RENDERS]
    train += [(name, audio) for name, audio in guitar if name[:2] in ("00", "01", "02", "03")]
    held += [(name, audio) for name, audio in recordings_of("guitarset_comp") if name[:2] in ("04", "05")]
    return [(name, audio) for name, audio in train if Path(audio).exists()], held


# Where each class's probability comes from when the music is moved up by `semitones`: the
# root-and-triad head holds "no chord" and then 12 roots for each of 6 triads, the bass head
# "none" and 12 notes. The other heads do not move.
def moved_up(semitones):
    source = np.arange(sum(HEADS))
    for kind in range(6):
        for root in range(12): source[1 + kind * 12 + root] = 1 + kind * 12 + (root - semitones) % 12
    for note in range(12): source[HEADS[0] + 1 + note] = HEADS[0] + 1 + (note - semitones) % 12
    return source


# The network's 100 scores for some frames as probabilities, one softmax per head.
def probabilities(scores):
    return torch.cat([torch.softmax(part, dim=-1) for part in torch.split(scores, HEADS, dim=-1)], dim=-1)


# Runs a model's network on a spectrogram of 252 bins a frame, shaped (clips, frames, 252). Returns
# the 100 scores of every frame.
def scores_of(model, features):
    return model.chordfor(torch.nn.functional.pad(features, (0, 4)))


# The five released copies, on a device.
def teacher_models(device):
    from confor_head16 import ChordNet
    models = []
    for checkpoint in sorted((RELEASED / "checkpoints/chordformer").glob("*.sdict")):
        model = ChordNet(None)
        model.use_gpu = model.use_data_parallel = False
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["net"])
        models.append(model.eval().to(device))
    return models


# Cuts one recording into clips and keeps, for each: every step-th frame of its spectrogram (all
# 288 bins, so that it can be slid by semitones later) and the teacher's probabilities averaged
# over each step frames. The clips are cut twice, the second time starting half a clip later,
# so that no part of a tune is always at a clip's edge.
def teach(audio_path, teachers, step, device):
    import librosa
    audio, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    frames, clip_frames, clips = 1 + len(audio) // HOP, frames_in(CLIP_SECONDS) // step * step, []
    for offset in (0, clip_frames // 2):
        for first in range(offset, frames, clip_frames):
            count = min(clip_frames, frames - first) // step * step
            if count < frames_in(SHORTEST_SECONDS): continue
            features = cqt_in_db(clip_audio(audio, first, count), 0.0)[:count].astype(np.float32)
            window = torch.from_numpy(features[None, :, FIRST_BIN:FIRST_BIN + NUM_BINS]).to(device)
            with torch.inference_mode(): said = torch.stack([probabilities(scores_of(model, window))[0] for model in teachers]).mean(dim=0)
            clips.append((features[::step].astype(np.float16), said.reshape(count // step, step, -1).mean(dim=1).cpu().numpy().astype(np.float16)))
    return clips


# A recording's clips for a step that is a multiple of 4, made from those kept for every 4th
# frame without running the teacher again: every (step / 4)-th of their frames, and the teacher's
# probabilities averaged over the same frames, which is the average over all `step` frames each
# one stands for. A clip's odd last frame is dropped. None if the every-4th clips are not kept.
def derived_from_every4(name, step):
    source = REPO / "eval/cache/distill_every4" / f"{name}.npz"
    if step % 4 or step == 4 or not source.exists(): return None
    data, factor, clips = np.load(source), step // 4, []
    for k in range(len(data.files) // 2):
        x, y = data[f"x{k}"], data[f"y{k}"]
        n = len(y) // factor * factor
        clips.append((x[:n:factor], y[:n].astype(np.float32).reshape(n // factor, factor, -1).mean(axis=1).astype(np.float16)))
    return clips


# The clips of a list of recordings, read from the folder where they are kept or made and kept there.
def clips_of(recordings, folder, step, device):
    teachers, clips = None, []
    for i, (name, audio_path) in enumerate(recordings):
        kept = folder / f"{name}.npz"
        if not kept.exists() and (made := derived_from_every4(name, step)) is not None:
            np.savez(kept, **{f"x{k}": x for k, (x, _) in enumerate(made)}, **{f"y{k}": y for k, (_, y) in enumerate(made)})
        if not kept.exists():
            if teachers is None: teachers = teacher_models(device)
            made = teach(audio_path, teachers, step, device)
            np.savez(kept, **{f"x{k}": x for k, (x, _) in enumerate(made)}, **{f"y{k}": y for k, (_, y) in enumerate(made)})
            print(f"  distilled {i + 1} of {len(recordings)}: {name}, {len(made)} clips", flush=True)
        data = np.load(kept)
        clips += [(data[f"x{k}"], data[f"y{k}"]) for k in range(len(data.files) // 2)]
    return clips


# How far the student's answers are from the teacher's on some clips of one length, all slid
# by `shift` semitones: the cross-entropy of each head, summed over the heads and averaged over
# the frames. Also the share of frames where the two pick the same root and triad. With a feature
# teacher and a weight (--match-features), the loss also carries how far the student's stream is
# from the feature teacher's after each block: the squared difference over the teacher's own size,
# averaged over the blocks. Both streams are 256 wide whatever was removed inside the blocks.
def distance(student, clips, shift, device, feature_teacher=None, weight=0.0):
    features = torch.from_numpy(np.stack([x[:, FIRST_BIN + 3 * shift:FIRST_BIN + 3 * shift + NUM_BINS] for x, _ in clips]).astype(np.float32)).to(device)
    said = torch.from_numpy(np.stack([y[:, moved_up(-shift)] for _, y in clips]).astype(np.float32)).to(device)
    caught = {"student": [], "teacher": []}
    hooks = []
    if weight:
        for who, model in (("student", student), ("teacher", feature_teacher)):
            hooks += [layer.register_forward_hook(lambda module, inputs, output, who=who: caught[who].append(output)) for layer in model.chordfor.conformer_layers]
        with torch.no_grad(): scores_of(feature_teacher, features)
    scores = scores_of(student, features)
    for hook in hooks: hook.remove()
    loss = sum(-(target * torch.log_softmax(part, dim=-1)).sum(dim=-1).mean() for part, target in zip(torch.split(scores, HEADS, dim=-1), torch.split(said, HEADS, dim=-1)))
    if weight:
        loss = loss + weight * sum(((s - t) ** 2).mean() / (t ** 2).mean() for s, t in zip(caught["student"], caught["teacher"])) / len(caught["teacher"])
    return loss, float((scores[..., :HEADS[0]].argmax(dim=-1) == said[..., :HEADS[0]].argmax(dim=-1)).float().mean())


# The parameter names of the matrices the export stores as whole numbers (linear in tools/make_models/export_model.py).
def rounded_names(model):
    # A matrix layer's weight, or the two weights of a low-rank one (tools/make_models/prune.py makes it a
    # Sequential of two)
    def matrix(prefix):
        return [f"{prefix}.{k}.weight" for k in (0, 1)] if isinstance(model.get_submodule(prefix), torch.nn.Sequential) else [f"{prefix}.weight"]
    names = matrix("chordfor.output_layer")
    for i in range(len(model.chordfor.conformer_layers)):
        layer = f"chordfor.conformer_layers.{i}"
        for ffn in ("ffn1", "ffn2"): names += matrix(f"{layer}.{ffn}.sequential.1") + matrix(f"{layer}.{ffn}.sequential.4")
        names += matrix(f"{layer}.conv_module.sequential.0") + matrix(f"{layer}.conv_module.sequential.5")
        low = getattr(model.get_submodule(f"{layer}.self_attn"), "in_proj_down", None) is not None  # low-rank query, key and value
        names += [f"{layer}.self_attn.in_proj_weight"] + ([f"{layer}.self_attn.in_proj_down"] if low else []) + matrix(f"{layer}.self_attn.out_proj")
    return names


# A weight as the export will store it: each row's largest weight becomes the last level, and
# every weight is rounded to a whole number of steps of that scale. The gradient passes the
# rounding by as if it were not there.
class RoundedRows(torch.nn.Module):
    def __init__(self, levels):
        super().__init__()
        self.levels = levels

    def forward(self, weight):
        if weight.numel() == 0: return weight  # an attention module with no heads left has empty matrices
        rows = weight.reshape(weight.shape[0], -1)
        scale = rows.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / self.levels
        stored = torch.clamp(torch.round(rows / scale), -self.levels, self.levels) * scale
        return (rows + (stored - rows).detach()).reshape(weight.shape)


# The same with each row's scale fitted to the row as the export fits it
# (export_model.fitted_scale): of the scales whose top level is a share of the row's largest
# weight, the one that rounds the row closest to itself.
class FittedRows(RoundedRows):
    def forward(self, weight):
        if weight.numel() == 0: return weight
        rows = weight.reshape(weight.shape[0], -1)
        with torch.no_grad():
            top = rows.abs().amax(dim=1, keepdim=True)
            top = torch.where(top == 0, torch.ones_like(top), top)
            shares = torch.tensor(FITTED, dtype=rows.dtype, device=rows.device).reshape(-1, 1, 1)
            scales = top[None] * shares / self.levels  # shares x rows x 1
            miss = ((torch.clamp(torch.round(rows[None] / scales), -self.levels, self.levels) * scales - rows[None]) ** 2).sum(dim=2)
            scale = scales.squeeze(2).gather(0, miss.argmin(dim=0, keepdim=True)).reshape(-1, 1)
        stored = torch.clamp(torch.round(rows / scale), -self.levels, self.levels) * scale
        return (rows + (stored - rows).detach()).reshape(weight.shape)


# Unstructured pruning: a weight times a fixed mask of ones and zeros, so the weights pruned
# stay zero while it learns.
class Masked(torch.nn.Module):
    def __init__(self, mask):
        super().__init__()
        self.register_buffer("mask", mask)

    def forward(self, weight):
        return weight * self.mask


# Prunes every big matrix without structure: in each row, the share `sparsity` of its weights
# smallest in size at the start of training is held at zero from then on (registered before
# the rounding, so the rounding sees the zeros).
def prune_weights(model, sparsity):
    from torch.nn.utils import parametrize
    for name in rounded_names(model):
        owner, attribute = name.rsplit(".", 1)
        module = model.get_submodule(owner)
        weight = getattr(module, attribute).detach()
        rows = weight.reshape(weight.shape[0], -1)
        drop = int(rows.shape[1] * sparsity)
        if weight.numel() == 0 or drop == 0: continue
        cut = rows.abs().kthvalue(drop, dim=1, keepdim=True).values
        parametrize.register_parametrization(module, attribute, Masked((rows.abs() > cut).to(weight.dtype).reshape(weight.shape)))


# Writes each pruned matrix's mask into its own weights, so that taking the parametrizations
# away leaves the zeros.
def keep_pruned(model):
    from torch.nn.utils import parametrize
    for name in rounded_names(model):
        owner, attribute = name.rsplit(".", 1)
        module = model.get_submodule(owner)
        if not parametrize.is_parametrized(module, attribute): continue
        for step in module.parametrizations[attribute]:
            if isinstance(step, Masked): module.parametrizations[attribute].original.data.mul_(step.mask)


# The groups of big matrices that mixed precision can give fewer bits, by a part of their
# names: the feed-forward modules, the convolution modules, attention and the output layer.
GROUPS = {"ff": ".ffn", "conv": ".conv_module.", "attn": ".self_attn.", "out": "output_layer"}


# The group a big matrix belongs to.
def group_of(name):
    return next(group for group, part in GROUPS.items() if part in name)


# Makes a model compute with its big matrices rounded to `bits`, or takes that away again (keeping
# the unrounded weights, which the export rounds the same way). With `low` = (groups, low bits), the
# matrices of those groups are rounded to the low bits with fitted scales instead: mixed precision.
def round_while_learning(model, bits, on=True, fitted=False, low=None):
    from torch.nn.utils import parametrize
    for name in rounded_names(model):
        owner, attribute = name.rsplit(".", 1)
        module = model.get_submodule(owner)
        if not on: parametrize.remove_parametrizations(module, attribute, leave_parametrized=False)
        elif low and group_of(name) in low[0]: parametrize.register_parametrization(module, attribute, FittedRows(2 ** (low[1] - 1) - 1))
        else: parametrize.register_parametrization(module, attribute, (FittedRows if fitted else RoundedRows)(2 ** (bits - 1) - 1))


# Folds each normalisation that a module's first matrix reads straight after into that matrix: the
# matrix's columns are multiplied by the norm's weights, and the norm's bias times the matrix goes
# into the matrix's bias. The norm is left with weights 1 and bias 0, held there while the student
# learns, so the export can leave them out. The four norms of each block that a first matrix reads
# fold (feed-forward twice, the convolution's, attention's); the block's last norm makes the stream
# itself, and the convolution's group norm feeds a SiLU, so those stay. Exact before rounding.
def fold_norms(model):
    # The matrix reading the norm: its columns are the norm's channels. For a low-rank pair, its
    # first matrix; the norm's bias then goes into the down matrix's bias, or (attention's down
    # matrix has none) into the up matrix's. Attention is torch's own as released, or
    # tools/make_models/prune.py's written-out kind; both keep in_proj_weight and in_proj_bias.
    def fold(norm, reader):
        gamma, beta = norm.weight.detach().clone(), norm.bias.detach().clone()
        if hasattr(reader, "in_proj_weight"):
            if getattr(reader, "in_proj_down", None) is not None:
                shift = reader.in_proj_weight @ (reader.in_proj_down @ beta)
                reader.in_proj_down.mul_(gamma[None, :])
            else:
                shift = reader.in_proj_weight @ beta
                reader.in_proj_weight.mul_(gamma[None, :])
            reader.in_proj_bias.add_(shift)
        else:
            first = reader[0] if isinstance(reader, torch.nn.Sequential) else reader
            w = first.weight.reshape(first.weight.shape[0], -1)  # a 1 x 1 convolution's weight is a matrix too
            first.bias.add_(w @ beta)
            w.mul_(gamma[None, :])
        norm.weight.fill_(1.0)
        norm.bias.zero_()
        norm.weight.requires_grad_(False)
        norm.bias.requires_grad_(False)

    with torch.no_grad():
        for layer in model.chordfor.conformer_layers:
            fold(layer.ffn1.sequential[0], layer.ffn1.sequential[1])
            fold(layer.conv_module.layer_norm, layer.conv_module.sequential[0])
            fold(layer.self_attn_layer_norm, layer.self_attn)
            fold(layer.ffn2.sequential[0], layer.ffn2.sequential[1])


# Cuts each depthwise convolution's kernel to its middle `taps` taps. Folded for every 4th frame
# (prune.with_folded_kernels), a 31-tap kernel starts with only its middle 9 taps not zero. A shorter kernel
# stores and runs fewer taps.
def cut_kernels(model, taps):
    for layer in model.chordfor.conformer_layers:
        old = layer.conv_module.sequential[2]
        reach, keep = old.kernel_size[0] // 2, taps // 2
        new = torch.nn.Conv1d(old.in_channels, old.out_channels, taps, padding=keep, groups=old.groups, bias=old.bias is not None)
        with torch.no_grad():
            new.weight.copy_(old.weight[:, :, reach - keep:reach + keep + 1])
            if old.bias is not None: new.bias.copy_(old.bias)
        layer.conv_module.sequential[2] = new


# The clips in groups of up to four of the same length, the clips and the groups in a new
# random order each time.
def groups_of(clips, rng):
    by_length = {}
    for index in rng.permutation(len(clips)): by_length.setdefault(len(clips[index][0]), []).append(clips[index])
    groups = [same[i:i + 4] for same in by_length.values() for i in range(0, len(same), 4)]
    return [groups[i] for i in rng.permutation(len(groups))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--every", type=int, default=4)
    parser.add_argument("--passes", type=int, default=20)
    parser.add_argument("--rate", type=float, default=3e-5)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--threads", type=int, help="with --device cpu, how many cores PyTorch may use (fewer keeps the laptop cool)")
    parser.add_argument("--feed-forward", type=float, default=0.0)
    parser.add_argument("--convolution", type=float, default=0.0)
    parser.add_argument("--heads", type=float, default=0.0)
    parser.add_argument("--no-attention", type=int, nargs="+", default=[], help="blocks (0 to 3) whose attention is taken out, as tools/make_models/prune.py does")
    parser.add_argument("--rank", type=int, default=0, help="feed-forward readouts at this low rank, as tools/make_models/prune.py makes them")
    parser.add_argument("--matrix-rank", type=int, default=0, help="every other big matrix at this low rank, as tools/make_models/prune.py makes them")
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--fitted", action="store_true", help="with --bits: each row's scale fitted to the row instead of set by its largest weight")
    parser.add_argument("--low-bits", type=int, default=0, help="mixed precision: the matrices of --low-groups get this many bits, with fitted scales")
    parser.add_argument("--low-groups", nargs="+", default=[], choices=list(GROUPS), help="ff, conv, attn, out: the groups that get --low-bits")
    parser.add_argument("--sparsity", type=float, default=0.0, help="unstructured pruning: this share of each big matrix's row, its smallest weights, held at zero")
    parser.add_argument("--linear-attention", action="store_true", help="linear attention instead of the softmax in every block (laptop only: the board's code has none)")
    parser.add_argument("--fold-norms", action="store_true", help="fold the norms that a module's first matrix reads into that matrix, held at 1 and 0 while it learns")
    parser.add_argument("--kernel", type=int, default=0, help="cut every depthwise kernel to its middle this many taps (odd, below 31)")
    parser.add_argument("--match-features", type=float, default=0.0, help="also match a full distilled model's stream after each block, with this weight")
    parser.add_argument("--feature-teacher", help="with --match-features: the kept student (eval/cache/students/NAME.pt) whose stream is matched, a full-width model")
    parser.add_argument("--seed", type=int, default=0, help="the random seed for the order of the clips and the semitones they are slid by (the name gets _seed<N> when not 0)")
    parser.add_argument("--pop", type=int, default=0, help="also learn from the audio of the first this many osu2017 songs, by file name; no labels are read (the name gets _pop<N>)")
    parser.add_argument("--name")
    args = parser.parse_args()
    if args.packed and args.bits not in (3, 4): parser.error("--packed stores 4-bit weights two to a byte, or 3-bit weights 32 to three words: give --bits 4 or 3 with it")
    if args.fitted and args.bits == 8: parser.error("--fitted fits the scale of weights rounded to fewer bits: give --bits with it")
    if bool(args.low_bits) != bool(args.low_groups) or (args.low_bits and args.bits == 8): parser.error("mixed precision takes --low-bits and --low-groups together, with --bits below 8")
    low = (args.low_groups, args.low_bits) if args.low_bits else None
    if args.match_features and not (args.feature_teacher and (REPO / "eval/cache/students" / f"{args.feature_teacher}.pt").exists()):
        parser.error("--match-features needs --feature-teacher NAME, a kept student in eval/cache/students")
    if args.sparsity and args.bits == 8: parser.error("--sparsity is written for rounded weights: give --bits with it")
    if args.threads: torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # Step 1: what the teacher says about every clip, made once and kept
    folder = REPO / "eval/cache" / f"distill_every{args.every}"
    folder.mkdir(parents=True, exist_ok=True)
    train_recordings, held_recordings = recordings(args.pop)
    print(f"{len(train_recordings)} recordings to learn from, {len(held_recordings)} held out, on {args.device}", flush=True)
    train, held = clips_of(train_recordings, folder, args.every, args.device), clips_of(held_recordings, folder, args.every, args.device)
    seconds = lambda clips: sum(len(x) for x, _ in clips) * args.every * HOP / SAMPLE_RATE
    print(f"{len(train)} clips to learn from ({seconds(train) / 3600:.1f} hours with both cuts), {len(held)} held out ({seconds(held) / 3600:.1f} hours)", flush=True)

    # Step 2: the student starts as the first released copy, with parts removed if that was asked for, and its
    # kernels folded for the slower rate
    smaller = args.feed_forward or args.convolution or args.heads or args.no_attention or args.rank or args.matrix_rank
    start = shrunk_model(args.feed_forward, args.convolution, args.heads, no_attention=args.no_attention, rank=args.rank, matrix_rank=args.matrix_rank)[0] if smaller else load_model()
    student = with_folded_kernels(start, args.every)
    if args.kernel:
        if args.kernel % 2 == 0 or not 1 <= args.kernel < 31: parser.error("--kernel takes an odd number of taps below 31")
        x = torch.from_numpy(held[0][0][None, :, FIRST_BIN:FIRST_BIN + NUM_BINS].astype(np.float32))
        with torch.no_grad(): before = scores_of(student.eval(), x)
        cut_kernels(student, args.kernel)
        with torch.no_grad(): after = scores_of(student.eval(), x)
        print(f"depthwise kernels cut to {args.kernel} taps: on a held-out clip the scores moved by at most {float((after - before).abs().max()):.2e} (the largest is {float(before.abs().max()):.1f})", flush=True)
    if args.fold_norms:
        x = torch.from_numpy(held[0][0][None, :, FIRST_BIN:FIRST_BIN + NUM_BINS].astype(np.float32))  # exactness check on a held-out clip
        with torch.no_grad(): before = scores_of(student.eval(), x)
        fold_norms(student)
        with torch.no_grad(): after = scores_of(student.eval(), x)
        print(f"norms folded into the matrices that read them: on a held-out clip the scores moved by at most {float((after - before).abs().max()):.2e} (the largest is {float(before.abs().max()):.1f})", flush=True)
    if args.linear_attention:
        for layer in student.chordfor.conformer_layers:
            if not hasattr(layer.self_attn, "linear"): parser.error("--linear-attention needs attention written out (prune.py's Attention): give --heads")
            layer.self_attn.linear = True
    if args.sparsity: prune_weights(student, args.sparsity)
    if args.bits < 8: round_while_learning(student, args.bits, fitted=args.fitted, low=low)
    student = student.to(args.device)
    feature_teacher = None
    if args.match_features:
        feature_teacher = with_folded_kernels(load_model(), args.every)
        feature_teacher.load_state_dict(torch.load(REPO / "eval/cache/students" / f"{args.feature_teacher}.pt", map_location="cpu", weights_only=True))
        feature_teacher = feature_teacher.eval().to(args.device)
        for weight in feature_teacher.parameters(): weight.requires_grad_(False)
        print(f"matching the stream of {args.feature_teacher} after each block, weight {args.match_features:g}", flush=True)
    steps = torch.optim.AdamW(student.parameters(), lr=args.rate, weight_decay=0.01)

    # How far the student is from the teacher on the held-out clips, not slid: the mean over the clips.
    def held_out():
        student.eval()
        with torch.inference_mode(): results = [distance(student, [clip], 0, args.device) for clip in held]
        return float(np.mean([float(loss) for loss, _ in results])), float(np.mean([same for _, same in results]))

    best, best_state = held_out(), copy.deepcopy(student.state_dict())
    print(f"before training: held-out distance {best[0]:.4f}, same root and triad as the teacher on {100 * best[1]:.1f}% of frames", flush=True)

    # Step 3: train, one step for each group of clips. The pass that leaves the student nearest
    # the teacher on the held-out clips is the one that is kept.
    for done in range(1, args.passes + 1):
        student.train()
        groups, total = groups_of(train, rng), 0.0
        for group in groups:
            loss, _ = distance(student, group, int(rng.choice(list(SHIFTS))), args.device, feature_teacher, args.match_features)
            steps.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            steps.step()
            total += float(loss.detach())
        now = held_out()
        print(f"pass {done}: training distance {total / len(groups):.4f}, held-out distance {now[0]:.4f}, same root and triad as the teacher on {100 * now[1]:.1f}%" + (" (kept)" if now[0] < best[0] else ""), flush=True)
        if now[0] < best[0]: best, best_state = now, copy.deepcopy(student.state_dict())

    # Step 4: write the kept student the way every model is written
    student.load_state_dict(best_state)
    student = student.to("cpu").eval()
    if args.sparsity: keep_pruned(student)
    if args.bits < 8: round_while_learning(student, args.bits, on=False)
    name = args.name or "distilled_" + (model_name(args.feed_forward, args.convolution, args.heads, no_attention=args.no_attention, rank=args.rank, matrix_rank=args.matrix_rank) + "_" if smaller else "") + f"every{args.every}" + (f"_k{args.kernel}" if args.kernel else "") + ("" if args.bits == 8 else f"_{args.bits}bit") + ("_fitted" if args.fitted else "") + (f"_{''.join(args.low_groups)}{args.low_bits}" if low else "") + (f"_sparse{round(100 * args.sparsity)}" if args.sparsity else "") + ("_linattn" if args.linear_attention else "") + ("_foldnorms" if args.fold_norms else "") + (f"_pop{args.pop}" if args.pop else "") + (f"_seed{args.seed}" if args.seed else "") + ("_packed" if args.packed else "")
    low_levels = {n: 2 ** (args.low_bits - 1) - 1 for n in rounded_names(student) if group_of(n) in args.low_groups} if low else None
    export(student, REPO / "models" / name, args.bits, args.every, args.packed, fitted=args.fitted, low=low_levels)

    # Step 5: keep the student's own weights too, unrounded, so that it can be exported again with
    # other settings
    kept = REPO / "eval/cache/students" / f"{name}.pt"
    kept.parent.mkdir(parents=True, exist_ok=True)
    torch.save(student.state_dict(), kept)
