"""Make ChordFormer smaller by removing parts of it, and export the result for the board.

  $PY -I tools/make_models/prune.py --feed-forward 75 --heads 50        from the repo root

In each module some hidden numbers are computed first, and a last matrix, the readout, turns them into what
the module adds to the stream. The tool runs the model as released over the ireal_fit tunes and records each
hidden number's mean and the mean product of every pair. From that it finds, for any set of kept parts, the
readout that best rebuilds the module's old output (least squares). Nothing is retrained, and JSIR, the test
set, is never read.

  --feed-forward P  remove P% of the hidden units of every feed-forward module (8 modules of 1024 units)
  --convolution P   remove P% of the channels of every convolution module (4 modules of 256 channels)
  --heads P         remove P% of the heads of every attention module (4 modules of 16 heads)
  --order greedy    the default: remove the part missed least once the others are refitted, refit, repeat
  --order activity  feed-forward only: remove the units whose own contribution to the output is smallest
  --order weights   feed-forward only: remove the units with the smallest weights, without any audio
  --no-repair       leave the kept parts' readout columns as they were instead of refitting them
  --clip-seconds S  the length of the clips the model is measured in (default 80)
  --bits B          round the big matrices' weights to B bits instead of 8 (see tools/make_models/export_model.py)
  --packed          with --bits 4: store the weights two to a byte, which halves the big matrices
  --every N ...     also fold the depthwise kernels for a model that reads every N-th frame, one export for each N
  --no-attention, --rank, --matrix-rank    see --help

Writes models/<name>, where model_name() below gives the name: prune_<P> with _conv<P>, _heads<P> and the
other settings added, then _every<N> for each N (models/full_every<N> when nothing is removed).
tools/score/evaluate.py --models scores those on a dataset, and firmware/chordformer runs them on the board.
The measurements are kept in eval/cache/ and reused: delete them to measure again.
"""
import argparse
import copy
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # leave the thesis repo and the model folder untouched
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # tools/, for its other folders: -I leaves it off the path

import numpy as np
import torch

from score.evaluate import FIRST_BIN, NUM_BINS, REPO, features_of, frames_in, recordings_of
from make_models.export_model import HEAD_WIDTH, export, load_model

RIDGE = 1e-3  # keeps the fits steady when hidden numbers move together: this share of their mean variance is added to each one's own
# The convolution modules' second refit runs the model, which still reads every frame, on 40 s clips with a
# pool of 8: one key per 0.19 s of sound, not the board's 0.37 s.
REFIT_POOL, REFIT_SECONDS = 8, 40


# Self-attention as torch.nn.MultiheadAttention computes it for this model, written out so that heads
# can be left out and so that what the heads produce can be watched (it passes through self.mixed).
# With pool above 1, that many neighbouring frames read share one key and one value, their average, as in
# the board's code. With no heads left, the module adds its readout's bias to every frame and nothing else.
class Attention(torch.nn.Module):
    def __init__(self, original, heads=None, pool=1):
        super().__init__()
        width, heads = original.embed_dim, list(range(original.num_heads)) if heads is None else list(heads)
        cols = np.concatenate([HEAD_WIDTH * h + np.arange(HEAD_WIDTH) for h in heads]) if heads else np.zeros(0, dtype=int)
        rows = np.concatenate([part * (original.in_proj_weight.shape[0] // 3) + cols for part in range(3)])
        self.in_proj_weight = torch.nn.Parameter(original.in_proj_weight.detach()[rows].clone())
        self.in_proj_bias = torch.nn.Parameter(original.in_proj_bias.detach()[rows].clone())
        self.out_proj = torch.nn.Linear(len(cols), width)
        fill(self.out_proj, original.out_proj.weight.detach().numpy()[:, cols], original.out_proj.bias.detach().numpy())
        self.embed_dim, self.num_heads, self.pool, self.mixed = width, len(heads), pool, torch.nn.Identity()
        self.register_parameter("in_proj_down", None)  # with a low rank (make_low_rank), every frame goes through it first
        self.linear = False  # linear attention instead of the softmax (tools/make_models/distill.py --linear-attention); the board's code has no such attention

    # The query, key and value matrix at a low rank: every frame first goes down to `down`'s rows,
    # which all three share, then up through in_proj_weight, now `up`. Averaging frames for a key
    # commutes with going down, so the board can average either way.
    def make_low_rank(self, down, up, bias):
        self.in_proj_down = torch.nn.Parameter(torch.from_numpy(np.asarray(down, dtype=np.float32)))
        self.in_proj_weight = torch.nn.Parameter(torch.from_numpy(np.asarray(up, dtype=np.float32)))
        self.in_proj_bias = torch.nn.Parameter(torch.from_numpy(np.asarray(bias, dtype=np.float32)))

    def forward(self, query, key=None, value=None, key_padding_mask=None, need_weights=False):
        # Several clips at once, as in training, are taken one after another: a clip only attends to itself
        if query.shape[1] > 1: return torch.cat([self.forward(query[:, clip:clip + 1])[0] for clip in range(query.shape[1])], dim=1), None
        if self.num_heads == 0: return self.out_proj.bias.expand(query.shape[0], -1).unsqueeze(1), None
        x, heads, pool = query[:, 0], self.num_heads, self.pool
        frames, inner, keys = len(x), self.num_heads * HEAD_WIDTH, -(-len(x) // pool)
        if self.in_proj_down is not None: x = x @ self.in_proj_down.T

        # Step 1: queries from every frame, keys and values from every frame or from averages of neighbours
        q = x @ self.in_proj_weight[:inner].T + self.in_proj_bias[:inner]
        if pool > 1:
            counts = torch.tensor([min(pool, frames - g * pool) for g in range(keys)], dtype=x.dtype)
            x = torch.zeros(keys, x.shape[1], dtype=x.dtype).index_add_(0, torch.arange(frames) // pool, x) / counts[:, None]
        key_value = x @ self.in_proj_weight[inner:].T + self.in_proj_bias[inner:]

        # Step 2: per head, how well each query matches each key, softmax, and the weighted mix of the values
        q = q.view(frames, heads, HEAD_WIDTH).transpose(0, 1)
        k = key_value[:, :inner].view(keys, heads, HEAD_WIDTH).transpose(0, 1)
        v = key_value[:, inner:].view(keys, heads, HEAD_WIDTH).transpose(0, 1)
        if self.linear:
            # Linear attention (Katharopoulos et al., 2020): a positive feature map, elu + 1, stands in
            # for the softmax's exponential, so each frame's result comes from two sums over the keys made
            # once per head: 16 x 16 numbers and 16 numbers, whatever the clip's length. A last key that
            # stands for fewer frames counts for less.
            fq, fk = torch.nn.functional.elu(q) + 1, torch.nn.functional.elu(k) + 1
            if pool > 1 and frames % pool: fk = torch.cat([fk[:, :-1], fk[:, -1:] * ((frames % pool) / pool)], dim=1)
            summed, norm = fk.transpose(1, 2) @ v, fk.sum(dim=1)
            mixed = self.mixed(((fq @ summed) / (fq @ norm.unsqueeze(2))).transpose(0, 1).reshape(frames, inner))
            return self.out_proj(mixed).unsqueeze(1), None
        match = q @ k.transpose(1, 2) / HEAD_WIDTH ** 0.5
        if pool > 1 and frames % pool: match[:, :, -1] += np.log((frames % pool) / pool)  # a last key that stands for fewer frames counts for less
        mixed = self.mixed((torch.softmax(match, dim=2) @ v).transpose(0, 1).reshape(frames, inner))
        return self.out_proj(mixed).unsqueeze(1), None


# A feed-forward module's readout at a low rank: down to `rank` numbers, then up to the
# stream's 256. As a Sequential its weights are named "sequential.4.0" and "sequential.4.1",
# which is how the export tells it apart.
class LowRankReadout(torch.nn.Sequential):
    def __init__(self, down, up, up_bias):
        super().__init__(torch.nn.Linear(down.shape[1], down.shape[0]), torch.nn.Linear(up.shape[1], up.shape[0]))
        fill(self[0], down, np.zeros(down.shape[0]))
        fill(self[1], up, up_bias)


# A matrix layer (a Linear, or a 1 x 1 convolution) at a low rank: two of the same kind, down
# to `rank` numbers with no bias and up again with `bias`. As a Sequential its weights are
# named "<layer>.0" and "<layer>.1", which is how the export tells it apart.
def factorized(layer, down, up, bias):
    kind = (lambda rows, cols: torch.nn.Conv1d(cols, rows, 1)) if isinstance(layer, torch.nn.Conv1d) else (lambda rows, cols: torch.nn.Linear(cols, rows))
    first, second = kind(*down.shape), kind(*up.shape)
    fill(first, down, np.zeros(down.shape[0]))
    fill(second, up, bias)
    return torch.nn.Sequential(first, second)


# A readout y = w h + b at a low rank: of the directions the module's output can take, keep the
# `rank` along which it varies most over the measured frames, and put the mean of what varied
# outside them into the bias. Then y = up (down h) + bias, with down = U' w and up = U for U
# those directions. Returns down, up, the bias, and the share of the output's variance kept.
def low_rank(mean, products, w, b, rank):
    values, vectors = np.linalg.eigh(w @ (products - np.outer(mean, mean)) @ w.T)
    order = np.argsort(values)[::-1]
    top = vectors[:, order[:rank]]
    return top.T @ w, top, b + (np.eye(len(b)) - top @ top.T) @ (w @ mean), values[order[:rank]].sum() / values.sum()


# Copies numpy values into a layer's weight and bias.
def fill(layer, weight, bias):
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(np.asarray(weight, dtype=np.float32)).reshape(layer.weight.shape))
        layer.bias.copy_(torch.from_numpy(np.asarray(bias, dtype=np.float32)))


# A copy of the model whose attention modules are the written-out kind, with the given pool.
def with_open_attention(model, pool=1):
    model = copy.deepcopy(model)
    for layer in model.chordfor.conformer_layers:
        if not isinstance(layer.self_attn, Attention): layer.self_attn = Attention(layer.self_attn)
        layer.self_attn.pool = pool
    return model.eval()


# Every module that parts can be removed from, in the order the network runs them: its name,
# its kind, the block it is in, the module whose output is its hidden numbers, its readout,
# and how many hidden numbers make one part.
def modules_of(model):
    found = []
    for i, layer in enumerate(model.chordfor.conformer_layers):
        conv = layer.conv_module.sequential
        found.append((f"block {i} ffn1", "feed-forward", layer, layer.ffn1.sequential[2], layer.ffn1.sequential[4], 1))
        found.append((f"block {i} conv", "convolution", layer, conv[4], conv[5], 1))
        found.append((f"block {i} attn", "attention", layer, layer.self_attn.mixed, layer.self_attn.out_proj, HEAD_WIDTH))
        found.append((f"block {i} ffn2", "feed-forward", layer, layer.ffn2.sequential[2], layer.ffn2.sequential[4], 1))
    return found


# A readout as a plain matrix and bias. A convolution's is a 1 x 1 convolution, which is a matrix too.
def readout_of(reader):
    return reader.weight.detach().reshape(reader.weight.shape[0], -1).numpy().astype(np.float64), reader.bias.detach().numpy().astype(np.float64)


# Every big matrix that reads the stream, in the order the network runs them: its name and the module whose
# output is the matrix's input (the stream after that module's normalisation). The output layer, which reads
# the last block's output, is listed itself: input_activity takes its input instead.
def stream_readers(model):
    found = []
    for i, layer in enumerate(model.chordfor.conformer_layers):
        found += [(f"block {i} ffn1 in", layer.ffn1.sequential[0]), (f"block {i} conv in", layer.conv_module.layer_norm),
                  (f"block {i} attn in", layer.self_attn_layer_norm), (f"block {i} ffn2 in", layer.ffn2.sequential[0])]
    return found + [("output in", model.chordfor.output_layer)]


# Each stream-reading matrix's input over recordings in clips: the mean of every input number
# and the mean product of every pair, over all frames, as measure_activity gives for the
# hidden numbers. Kept in eval/cache/ and read back.
def input_activity(model, recordings, clip_frames, saved):
    if saved.exists():
        data = np.load(saved)
        return {name: (data[name + " mean"], data[name + " products"]) for name, _ in stream_readers(model)}
    sums, products, frames = {}, {}, 0
    def add(name, x):
        x = x.reshape(-1, x.shape[-1]).double()
        sums[name] = sums.get(name, 0) + x.sum(dim=0).numpy()
        products[name] = products.get(name, 0) + (x.T @ x).numpy()
    hooks = []
    for name, module in stream_readers(model):
        if name == "output in": hooks.append(module.register_forward_pre_hook(lambda m, inputs, name=name: add(name, inputs[0])))
        else: hooks.append(module.register_forward_hook(lambda m, inputs, output, name=name: add(name, output)))
    with torch.inference_mode():
        for done, (name, audio) in enumerate(recordings, 1):
            for clip in clips_of(audio, clip_frames):
                model(clip)
                frames += clip.shape[1]
            print(f"  measured inputs {done} of {len(recordings)}: {name}", flush=True)
    for hook in hooks: hook.remove()
    activity = {name: (sums[name] / frames, products[name] / frames) for name in sums}
    saved.parent.mkdir(parents=True, exist_ok=True)
    np.savez(saved, **{f"{name} mean": mean for name, (mean, _) in activity.items()}, **{f"{name} products": p for name, (_, p) in activity.items()})
    return activity


# The model's input for a recording, clip by clip, as the network takes it.
def clips_of(audio, clip_frames):
    features = torch.from_numpy(features_of(audio)[1][:, FIRST_BIN:FIRST_BIN + NUM_BINS])
    return [features[first:first + clip_frames].view(1, -1, NUM_BINS) for first in range(0, len(features), clip_frames)]


# Runs the model over recordings in clips. Returns, for every module, each hidden number's
# mean and the mean product of every pair of them, over all frames.
def measure_activity(model, recordings, clip_frames):
    sums, products, frames = {}, {}, 0

    # Step 1: catch every module's hidden numbers, one row per frame. A convolution's come as
    # channels by frames.
    def watch(name, kind):
        def add(module, inputs, output):
            hidden = (output[0].T if kind == "convolution" else output.reshape(-1, output.shape[-1])).double()
            sums[name] = sums.get(name, 0) + hidden.sum(dim=0).numpy()
            products[name] = products.get(name, 0) + (hidden.T @ hidden).numpy()
        return add
    hooks = [watched.register_forward_hook(watch(name, kind)) for name, kind, _, watched, _, _ in modules_of(model)]

    # Step 2: run every recording clip by clip
    with torch.inference_mode():
        for done, (name, audio) in enumerate(recordings, 1):
            for clip in clips_of(audio, clip_frames):
                model(clip)
                frames += clip.shape[1]
            print(f"  measured {done} of {len(recordings)}: {name}", flush=True)
    for hook in hooks: hook.remove()
    return {name: (sums[name] / frames, products[name] / frames) for name in sums}, frames


# How the hidden numbers vary together around their means, with a little added to each one's
# own variance (see RIDGE).
def steadied_covariance(mean, products):
    covariance = products - np.outer(mean, mean)
    return covariance + RIDGE * np.diag(covariance).mean() * np.eye(len(mean))


# The order in which to remove a module's parts, the least missed first. A part is `group` hidden numbers.
def removal_order(order, mean, products, w_in, w_out, group):
    if order == "weights": return list(np.argsort(np.linalg.norm(w_in, axis=1) * np.linalg.norm(w_out, axis=0)))
    if order == "activity": return list(np.argsort(np.diag(products) * (w_out ** 2).sum(axis=0)))

    # Greedy. With the other parts refitted, removing part s raises the squared error of the module's
    # output by trace(w_s inverse_ss^-1 w_s'), where inverse is the inverse covariance. Take the
    # cheapest part, fold its work into the others, take it out of the inverse, and look again.
    inverse, w, count = np.linalg.inv(steadied_covariance(mean, products)), w_out.copy(), len(mean) // group
    left, removed = np.ones(count, bool), []
    for _ in range(count):
        if group == 1: cost = (w ** 2).sum(axis=0) / np.diag(inverse)
        else: cost = np.array([np.trace(w[:, g * group:(g + 1) * group] @ np.linalg.solve(inverse[g * group:(g + 1) * group, g * group:(g + 1) * group], w[:, g * group:(g + 1) * group].T)) for g in range(count)])
        best = int(np.argmin(np.where(left, cost, np.inf)))
        s = slice(best * group, (best + 1) * group)
        gain = np.linalg.solve(inverse[s, s], inverse[s])
        w, inverse = w - w[:, s] @ gain, inverse - inverse[:, s] @ gain
        inverse[s, :], inverse[:, s], w[:, s] = 0, 0, 0
        inverse[s, s] = np.eye(group)  # the removed numbers no longer take part, and the matrix stays usable
        left[best] = False
        removed.append(best)
    return removed


# The readout with which the kept hidden numbers best rebuild the module's old output: a least-squares
# fit over the measured frames. Returns its matrix, with one column per kept number, and its bias.
def refit(mean, products, w_out, b_out, kept):
    covariance = steadied_covariance(mean, products)
    w = np.linalg.solve(covariance[np.ix_(kept, kept)], (w_out @ covariance[:, kept]).T).T
    return w, b_out + w_out @ mean - w @ mean[kept]


# How far a module's new output is from its old one over the measured frames, as a share of
# how much the old one varies.
def output_error(mean, products, w_out, b_out, kept, w, b):
    change, shift = w_out.copy(), b_out - b
    change[:, kept] -= w
    error = np.einsum("ij,jk,ik->", change, products, change) + 2 * shift @ (change @ mean) + shift @ shift
    return error / np.einsum("ij,jk,ik->", w_out, products - np.outer(mean, mean), w_out)


# Leaves a feed-forward module only the kept hidden units, with a new readout for them.
def shrink_feed_forward(ffn, kept, w, b):
    old = ffn.sequential[1]
    ffn.sequential[1] = torch.nn.Linear(old.in_features, len(kept))
    fill(ffn.sequential[1], old.weight.detach().numpy()[kept], old.bias.detach().numpy()[kept])
    ffn.sequential[4] = torch.nn.Linear(len(kept), old.in_features)
    fill(ffn.sequential[4], w, b)


# Leaves a convolution module only the kept channels, with a new readout for them. A channel
# is two rows of the first matrix (its value and its gate), one filter, one pair of
# normalisation numbers and one readout column.
def shrink_convolution(conv, kept, w, b):
    seq, count, kept = conv.sequential, len(kept), np.asarray(kept)
    old_in, old_filter, old_norm = seq[0], seq[2], seq[3]
    both = np.concatenate([kept, old_filter.in_channels + kept])
    seq[0] = torch.nn.Conv1d(old_in.in_channels, 2 * count, 1)
    fill(seq[0], old_in.weight.detach().numpy()[both], old_in.bias.detach().numpy()[both])
    seq[2] = torch.nn.Conv1d(count, count, old_filter.kernel_size[0], padding=old_filter.padding[0], groups=count)
    fill(seq[2], old_filter.weight.detach().numpy()[kept], old_filter.bias.detach().numpy()[kept])
    seq[3] = torch.nn.GroupNorm(1, count)
    fill(seq[3], old_norm.weight.detach().numpy()[kept], old_norm.bias.detach().numpy()[kept])
    seq[5] = torch.nn.Conv1d(count, old_in.in_channels, 1)
    fill(seq[5], w, b)


# The hidden numbers a convolution module computes from its input, one row per frame:
# everything before its readout.
def convolution_hidden(conv, module_input):
    x = conv.layer_norm(module_input).transpose(1, 2)
    for step in list(conv.sequential)[:5]: x = step(x)
    return x[0].T


# Refits the readout of every convolution module of a shrunk model on what the shrunk module really computes:
# for the inputs the module gets in the model it was cut from, the readout that best rebuilds what the old
# module gave. A convolution module normalises its channels by a mean and variance taken over all of them, so
# its kept channels do not compute what they did before, and the first refit does not hold for them.
def refit_convolutions(shrunk, original, recordings, clip_frames):
    pairs = [(old.conv_module, new.conv_module) for old, new in zip(original.chordfor.conformer_layers, shrunk.chordfor.conformer_layers)]
    totals = [dict(frames=0, h=0, y=0, hh=0, hy=0, yy=0) for _ in pairs]

    # Step 1: for every frame, the shrunk module's hidden numbers h and the old module's output y,
    # summed as h, y, h h' and h y'
    def watch(total, new):
        def add(module, inputs, output):
            h, y = convolution_hidden(new, inputs[0]).double(), output[0].double()
            total["frames"] += len(h)
            total["h"], total["y"] = total["h"] + h.sum(dim=0).numpy(), total["y"] + y.sum(dim=0).numpy()
            total["hh"], total["hy"], total["yy"] = total["hh"] + (h.T @ h).numpy(), total["hy"] + (h.T @ y).numpy(), total["yy"] + float((y * y).sum())
        return add
    hooks = [old.register_forward_hook(watch(total, new)) for total, (old, new) in zip(totals, pairs)]
    with torch.inference_mode():
        for _, audio in recordings:
            for clip in clips_of(audio, clip_frames): original(clip)
    for hook in hooks: hook.remove()

    # Step 2: least squares, module by module. Returns how far each new output is from the old
    # one, as a share of the old one's variance.
    errors = []
    for total, (_, new) in zip(totals, pairs):
        mean_h, mean_y = total["h"] / total["frames"], total["y"] / total["frames"]
        hh = total["hh"] / total["frames"] - np.outer(mean_h, mean_h)
        hy = total["hy"] / total["frames"] - np.outer(mean_h, mean_y)
        w = np.linalg.solve(hh + RIDGE * np.diag(hh).mean() * np.eye(len(hh)), hy).T
        fill(new.sequential[5], w, mean_y - w @ mean_h)
        variance = total["yy"] / total["frames"] - mean_y @ mean_y
        errors.append((variance - 2 * (w * hy.T).sum() + ((w @ hh) * w).sum()) / variance)
    return errors


# A copy of a model with every depthwise kernel folded for frames that come `step` times less often. A
# new tap, `step` old frames from its neighbours, is the sum of the old taps within `step` frames of it,
# each weighted by how near it is: what the old kernel does to frames drawn in by straight lines between
# the frames the model now reads. The kernel keeps its places, with zeros in the ones no longer used,
# because the board's code has one kernel size. Run on every 4th frame with its kernels as released, the
# model loses 29 points of majmin on held-out iReal; with the kernels folded it loses 0.6.
def with_folded_kernels(model, step):
    model = copy.deepcopy(model)
    for layer in model.chordfor.conformer_layers:
        conv = layer.conv_module.sequential[2]
        reach = (conv.kernel_size[0] - 1) // 2
        offsets, old = torch.arange(-reach, reach + 1, dtype=torch.float32), conv.weight.data.clone()
        conv.weight.data.zero_()
        last = -(-reach // step)  # the outermost new tap that still has old taps within `step` frames of it
        for tap in range(-last, last + 1):
            conv.weight.data[:, 0, reach + tap] = (old[:, 0] * torch.clamp(1 - (offsets - step * tap).abs() / step, min=0)).sum(dim=1)
    return model.eval()


# The name of the folder in models/ for a model with these shares of its parts removed. Blocks
# whose attention is taken out add "noattn" and their numbers ("noattn01" for the first two),
# and low-rank feed-forward readouts "rank" and the rank.
def model_name(feed_forward=0.0, convolution=0.0, heads=0.0, order="greedy", repair=True, bits=8, packed=False, no_attention=(), rank=0, matrix_rank=0):
    parts = []
    if feed_forward or convolution or heads:
        parts.append(f"prune_{feed_forward:g}" + (f"_conv{convolution:g}" if convolution else "") + (f"_heads{heads:g}" if heads else ""))
    if no_attention: parts.append("noattn" + "".join(str(block) for block in sorted(no_attention)))
    if rank: parts.append(f"rank{rank}")
    if matrix_rank: parts.append(f"mrank{matrix_rank}")
    if not parts: return "full"
    return ("_".join(parts) + ("" if order == "greedy" else f"_{order}") + ("" if repair else "_norepair")
            + ("" if bits == 8 else f"_{bits}bit") + ("_packed" if packed else ""))


# The model as released with these shares (percent) of its parts removed and the readouts of what
# is kept refitted. The blocks in no_attention keep no attention heads at all: their attention adds
# only its refitted bias, the mean of what it added before. With a rank, every feed-forward readout
# is then made low-rank (low_rank above), and with a matrix rank every other big matrix too.
# Returns the PyTorch model, and for every module a note on how far its output is from the old one.
def shrunk_model(feed_forward=0.0, convolution=0.0, heads=0.0, order="greedy", repair=True, clip_seconds=80.0, no_attention=(), rank=0, matrix_rank=0):
    removed = {"feed-forward": feed_forward, "convolution": convolution, "attention": heads}

    # Step 1: how the hidden numbers of the model as released behave on the tunes set aside for this.
    # Measuring takes several minutes, so the result is kept and read back by later runs.
    model, recordings = with_open_attention(load_model()), recordings_of("ireal_fit")
    saved = REPO / "eval/cache" / f"activity_ireal_fit_{clip_seconds:g}s.npz"
    if saved.exists():
        data = np.load(saved)
        activity = {name: (data[name + " mean"], data[name + " products"]) for name, *_ in modules_of(model)}
        print(f"activity read from {saved.relative_to(REPO)}", flush=True)
    else:
        print(f"measuring every module on {len(recordings)} ireal_fit tunes in {clip_seconds:g} s clips", flush=True)
        activity, frames = measure_activity(model, recordings, frames_in(clip_seconds))
        print(f"measured {frames} frames, {frames * 512 / 22050 / 60:.0f} minutes")
        saved.parent.mkdir(parents=True, exist_ok=True)
        np.savez(saved, **{f"{name} mean": mean for name, (mean, _) in activity.items()}, **{f"{name} products": products for name, (_, products) in activity.items()})

    # Step 2: module by module, choose the parts to keep, cut the module down to them and give it its new
    # readout. Units and channels are kept in fours, which is how the board's multiply takes columns.
    pruned, notes, kept_of = copy.deepcopy(model), [], {}
    for name, kind, layer, _, reader, group in modules_of(pruned):
        taken_out = kind == "attention" and int(name.split()[1]) in no_attention
        made_low = rank and kind == "feed-forward"
        if not removed[kind] and not taken_out and not made_low: continue
        (mean, products), (w_out, b_out), parts = activity[name], readout_of(reader), len(activity[name][0]) // group
        ffn = layer.ffn1 if name.endswith("ffn1") else layer.ffn2
        if removed[kind] or taken_out:
            keep = max(1, round(parts * (1 - removed[kind] / 100))) if kind == "attention" else max(4, round(parts * (1 - removed[kind] / 100) / 4) * 4)
            if taken_out: keep = 0
            w_in = ffn.sequential[1].weight.detach().numpy().astype(np.float64) if kind == "feed-forward" else None
            kept_parts = np.sort(removal_order(order, mean, products, w_in, w_out, group)[parts - keep:]) if keep else np.zeros(0, dtype=int)
            kept = np.concatenate([np.arange(part * group, (part + 1) * group) for part in kept_parts]) if keep else np.zeros(0, dtype=int)
            if not keep: w, b = np.zeros((len(b_out), 0)), b_out + w_out @ mean  # nothing kept: the best constant is the old output's mean
            else: w, b = refit(mean, products, w_out, b_out, kept) if repair else (w_out[:, kept], b_out)
            notes.append(f"{name} keeps {keep} of {parts}, off by {100 * output_error(mean, products, w_out, b_out, kept, w, b):.1f}%")
            if kind == "feed-forward": shrink_feed_forward(ffn, kept, w, b)
            if kind == "convolution": shrink_convolution(layer.conv_module, kept, w, b)
            if kind == "attention":
                layer.self_attn = Attention(layer.self_attn, kept_parts)
                fill(layer.self_attn.out_proj, w, b)
        else: kept, w, b = np.arange(len(mean)), w_out, b_out
        kept_of[name] = kept
        if made_low:
            down, up, bias, share = low_rank(mean[kept], products[np.ix_(kept, kept)], w, b, rank)
            ffn.sequential[4] = LowRankReadout(down, up, bias)
            notes.append(f"{name} readout at rank {rank}: keeps {100 * share:.1f}% of its output's variance")
    pruned.eval()

    # Step 3: the convolution modules' second refit, with the model, which still reads every frame, run on
    # 40 s clips with a pool of 8 (REFIT_SECONDS, REFIT_POOL): one key per 0.19 s of sound, not the board's 0.37 s
    if convolution and repair:
        print(f"refitting the convolution readouts on {len(recordings)} ireal_fit tunes, pool {REFIT_POOL}, {REFIT_SECONDS} s clips", flush=True)
        pruned = with_open_attention(pruned, REFIT_POOL)
        errors = refit_convolutions(pruned, with_open_attention(model, REFIT_POOL), recordings, frames_in(REFIT_SECONDS))
        pruned = with_open_attention(pruned, 1)
        notes.append("convolution modules after their second refit, off by " + ", ".join(f"{100 * error:.1f}%" for error in errors))

    # Step 4: with a matrix rank, every other big matrix at that low rank (low_rank above), each in the
    # measure of what it receives: the stream's measured inputs for those that read the stream
    # (input_activity), the hidden numbers for the readouts. Measured on the model as released, so for a
    # pruned model the later blocks' inputs are approximate. A matrix too small to gain is left whole.
    if matrix_rank:
        inputs = input_activity(model, recordings, frames_in(clip_seconds), REPO / "eval/cache" / f"inputs_ireal_fit_{clip_seconds:g}s.npz")
        def matrix_of(layer): return layer.weight.detach().reshape(layer.weight.shape[0], -1).numpy().astype(np.float64), layer.bias.detach().numpy().astype(np.float64)
        def fit(name, mean, products, w, b):
            if matrix_rank * (w.shape[0] + w.shape[1]) >= w.shape[0] * w.shape[1]: return None
            down, up, bias, share = low_rank(mean, products, w, b, matrix_rank)
            notes.append(f"{name} at rank {matrix_rank}: keeps {100 * share:.1f}% of its output's variance")
            return down, up, bias
        def hidden(name):
            (mean, products), kept = activity[name], kept_of.get(name, np.arange(len(activity[name][0])))
            return mean[kept], products[np.ix_(kept, kept)]
        for i, layer in enumerate(pruned.chordfor.conformer_layers):
            for part in ("ffn1", "ffn2"):
                sequence = getattr(layer, part).sequential
                if (made := fit(f"block {i} {part} in", *inputs[f"block {i} {part} in"], *matrix_of(sequence[1]))): sequence[1] = factorized(sequence[1], *made)
            conv = layer.conv_module.sequential
            if (made := fit(f"block {i} conv in", *inputs[f"block {i} conv in"], *matrix_of(conv[0]))): conv[0] = factorized(conv[0], *made)
            if (made := fit(f"block {i} conv out", *hidden(f"block {i} conv"), *matrix_of(conv[5]))): conv[5] = factorized(conv[5], *made)
            attention = layer.self_attn
            if attention.num_heads:
                w, b = attention.in_proj_weight.detach().numpy().astype(np.float64), attention.in_proj_bias.detach().numpy().astype(np.float64)
                if (made := fit(f"block {i} attn in", *inputs[f"block {i} attn in"], w, b)): attention.make_low_rank(*made)
                if (made := fit(f"block {i} attn out", *hidden(f"block {i} attn"), *matrix_of(attention.out_proj))): attention.out_proj = factorized(attention.out_proj, *made)
        output = pruned.chordfor.output_layer
        if (made := fit("output", *inputs["output in"], *matrix_of(output))): pruned.chordfor.output_layer = factorized(output, *made)
        pruned.eval()
    return pruned, notes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--feed-forward", type=float, default=0.0)
    parser.add_argument("--convolution", type=float, default=0.0)
    parser.add_argument("--heads", type=float, default=0.0)
    parser.add_argument("--order", choices=["greedy", "activity", "weights"], default="greedy")
    parser.add_argument("--no-repair", action="store_true")
    parser.add_argument("--clip-seconds", type=float, default=80.0)
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--every", type=int, nargs="+", default=[])
    parser.add_argument("--no-attention", type=int, nargs="+", default=[], help="blocks (0 to 3) whose attention is taken out")
    parser.add_argument("--rank", type=int, default=0, help="every feed-forward readout at this low rank, a multiple of 8")
    parser.add_argument("--matrix-rank", type=int, default=0, help="every other big matrix at this low rank, a multiple of 8")
    args = parser.parse_args()
    if not (args.feed_forward or args.convolution or args.heads or args.every or args.no_attention or args.rank or args.matrix_rank): parser.error("nothing to do: models/full is the model as released")
    if args.rank % 8 or args.rank >= 256 or args.matrix_rank % 8 or args.matrix_rank >= 256: parser.error("--rank and --matrix-rank must be multiples of 8 below 256: the board's multiply takes columns eight at a time")
    if args.order != "greedy" and (args.convolution or args.heads): parser.error("--order activity and weights exist for feed-forward units only")
    if args.packed and args.bits != 4: parser.error("--packed stores 4-bit weights two to a byte: give --bits 4 with it")
    torch.set_num_threads(4)

    # Step 1: the smaller model
    pruned, notes = shrunk_model(args.feed_forward, args.convolution, args.heads, args.order, not args.no_repair, args.clip_seconds, args.no_attention, args.rank, args.matrix_rank)
    name = model_name(args.feed_forward, args.convolution, args.heads, args.order, not args.no_repair, args.bits, args.packed, args.no_attention, args.rank, args.matrix_rank)
    print(f"\n{name}: each module's output against its old one, as a share of the old one's variance on the measured frames")
    for note in notes: print("  " + note)

    # Step 2: export it the way the model as released is exported, or once for each slower frame
    # rate asked for, with the depthwise kernels folded to suit it
    if not args.every: export(pruned, REPO / "models" / name, args.bits, packed=args.packed)
    for step in args.every: export(with_folded_kernels(pruned, step), REPO / "models" / f"{name}_every{step}", args.bits, step, args.packed)
