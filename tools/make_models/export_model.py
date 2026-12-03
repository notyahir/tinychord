"""Export one whole ChordFormer model for the board, with a test clip and PyTorch's answers.

  $PY -I tools/make_models/export_model.py        from the repo root

Run as a program it exports the first released copy, into models/full/. tools/make_models/prune.py, tools/make_models/distill.py and
tools/make_models/reexport.py build their models in PyTorch and call export(). It writes two files into models/<name>/:
  data.bin         everything the board needs that is not code, in three parts:
                   the model: every weight. Big matrices as whole numbers with one scale per row (8 bits, or
                   fewer), the rest as floats.
                   the chords the decoder chooses between, and which class each one wants from each head.
                   a test clip: the spectrogram of a few seconds of audio, and PyTorch's answers for it twice
                   (from the float weights, and from the same rounded weights the board uses):
                   first the scores, then the chord the original decoder picks for every frame.
  clip_blocks.bin  what PyTorch has after each of the four blocks with the rounded weights,
                   for finding where a port goes wrong. No tool here reads it.

The model part starts with three letters and a digit that say how it is laid out. "TCM": every big matrix
whole. "TCL": feed-forward readouts may be low-rank. "TCR": any big matrix may be. "TCH": a "TCR" file with
every other number as a 16-bit float. The digit is 3 (a weight a byte), 4 (4-bit weights two to a byte) or 5
(3-bit weights, 32 to three words).

firmware/common/data_file.h finds the three parts of data.bin, chordformer.h reads the model
in exactly the order it is written here, and decoder.h reads the chords.
"""
import copy
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True  # leave the third-party model folder untouched
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # tools/, for its other folders: -I leaves it off the path

import librosa
import numpy as np
import torch

from paths import RELEASED, REPO, SOURCE, TEST_CLIP

CHECKPOINT = RELEASED / "checkpoints/chordformer/chordformer_head16(1.0,1.0)_s0.best.sdict"
FIRST_BIN, NUM_BINS = 18, 252  # the slice of the 288-bin CQT the model reads
WIDTH, HIDDEN, HEADS, HEAD_WIDTH = 256, 1024, 16, 16  # the sizes of the model as released, which nothing may exceed

rounded = {}  # every value stored other than as it is in PyTorch, as the float value the board will use
whole = set()  # the names in `rounded` of the matrices stored as whole numbers
real = set()  # the names of the model's own weights (attention_in adds a zero bias that the model does not have)
levels = 127  # the largest whole number a weight is stored as: 127 for 8 bits, 7 for 4
packing = False  # 4-bit weights stored two to a byte
tripling = False  # 3-bit weights stored 32 to three words ("TCR5" and "TCH5" files)
low_ranking = False  # some feed-forward readouts are two matrices, so every feed-forward module says its readout's rank
ranking = False  # other big matrices are two too, so every big matrix says its rank ("TCR" files)
halving = False  # every other number as a 16-bit float, laid out as a "TCR" file otherwise ("TCH" files)
fitting = False  # each row's scale fitted to the row (fitted_scale) instead of set by its largest weight
low_levels = {}  # mixed precision: big matrices stored with fewer levels than the rest, by name, each with fitted scales
FITTED = [round(1 - 0.05 * k, 2) for k in range(17)]  # the shares of a row's largest weight tried as its top level: 1.0 to 0.2


# The scale, among those whose top level is a share of the row's largest weight (FITTED), that
# rounds each row of w closest to itself in squared error. With few levels it clips the
# largest weights so that the rest are not rounded to zero: with 2 bits a weight is -1, 0 or
# +1 times the scale, and with the largest weight as the top level most are 0.
def fitted_scale(w, top_level=None):
    last = levels if top_level is None else top_level  # the largest whole number stored: `levels` unless a matrix has its own
    top = np.abs(w).max(axis=1)
    top[top == 0] = 1
    best, error = top / last, np.full(w.shape[0], np.inf)
    for share in FITTED:
        scale = top * share / last
        miss = ((np.clip(np.round(w / scale[:, None]), -last, last) * scale[:, None] - w) ** 2).sum(axis=1)
        better = miss < error
        best[better], error[better] = scale[better], miss[better]
    return best


# The rows of a matrix layer, or of a low-rank pair's second matrix.
def rows_of(state, prefix):
    return state[prefix + ".weight"].shape[0] if prefix + ".weight" in state else state[prefix + ".1.weight"].shape[0]


# Packs one big matrix in a "TCR" file: its rank, then one matrix (rank 0) or the low-rank pair's
# two (tools/make_models/prune.py factorized: "<prefix>.0" goes down to the rank, "<prefix>.1" up again).
def matrix(state, prefix):
    if prefix + ".0.weight" not in state: return struct.pack("<I", 0) + linear(state, prefix + ".weight", prefix + ".bias")
    rank = state[prefix + ".0.weight"].shape[0]
    if rank % 8 or rank >= WIDTH: sys.exit(f"{prefix} has rank {rank}: it must be a multiple of 8 below {WIDTH}")
    return struct.pack("<I", rank) + linear(state, prefix + ".0.weight", prefix + ".0.bias") + linear(state, prefix + ".1.weight", prefix + ".1.bias")


# Packs attention's query, key and value matrix in a "TCR" file: low-rank when tools/make_models/prune.py
# gave it a shared first step (in_proj_down, with no bias), else one matrix.
def attention_in(state, name):
    down = name + ".self_attn.in_proj_down"
    up = linear(state, name + ".self_attn.in_proj_weight", name + ".self_attn.in_proj_bias")
    if down not in state: return struct.pack("<I", 0) + up
    state[down + "_bias"] = np.zeros(state[down].shape[0], dtype=np.float32)
    return struct.pack("<I", state[down].shape[0]) + linear(state, down, down + "_bias") + up


# Builds the first released copy the same way the local model runner does.
def load_model():
    sys.path.insert(0, str(SOURCE))
    from confor_head16 import ChordNet
    model = ChordNet(None)
    model.use_gpu = False
    model.use_data_parallel = False
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state["net"], strict=True)
    return model.eval()


# Returns the spectrogram of the test clip: one row of 252 CQT bins per frame.
def excerpt_features():
    from extractors.cqt import CQTV2
    audio, sample_rate = librosa.load(str(TEST_CLIP), sr=22050, mono=True)
    entry = SimpleNamespace(music=audio, prop=SimpleNamespace(sr=sample_rate, hop_length=512))
    return CQTV2().extract(entry)[:, FIRST_BIN:FIRST_BIN + NUM_BINS].astype(np.float32)


# Runs the model and returns its scores, the size of each of its six output heads, and the
# output of every block.
def run_pytorch(model, features):
    blocks = []
    hooks = [layer.register_forward_hook(lambda module, inputs, output: blocks.append(output.detach())) for layer in model.chordfor.conformer_layers]
    with torch.inference_mode(): heads = model(torch.from_numpy(features).view(1, len(features), NUM_BINS))
    for hook in hooks: hook.remove()
    scores = torch.cat(heads, dim=1).numpy()
    return scores, [h.shape[1] for h in heads], [b.reshape(len(features), -1).numpy() for b in blocks]


# Packs float values as raw 32-bit floats.
def floats(tensor):
    return np.asarray(tensor, dtype=np.float32).tobytes()


# Packs numbers the model keeps as floats (norms, biases, the matrices' row scales, the depthwise taps):
# 32-bit floats, or in a "TCH" file 16-bit floats padded to a multiple of 4 bytes, which chordformer.h widens
# back to 32 bits as it loads the model. Widening is exact, so the board then holds exactly the rounded
# values, and PyTorch's check run uses them too (`rounded`) when `key` names one of the model's weights.
def params(value, key=None):
    if not halving: return floats(value)
    half = np.asarray(value, dtype=np.float16)
    if key in real: rounded[key] = half.astype(np.float32)
    return half.tobytes() + b"\0" * (-half.nbytes % 4)


# Packs a normalisation layer: its weight, then its bias.
def norm(state, name):
    return params(state[name + ".weight"], name + ".weight") + params(state[name + ".bias"], name + ".bias")


# Packs a big matrix as whole numbers, a byte each: one scale per row, the bias, then the rows, padded
# to a multiple of 4 bytes. The scale makes the row's largest weight the last level there is: 127 with
# 8 bits. The board's multiply takes columns four at a time, so their number must be a multiple of 4.
def linear(state, weight_name, bias_name):
    weight = state[weight_name]
    w, bias = weight.reshape(weight.shape[0], int(np.prod(weight.shape[1:]))), state[bias_name]  # explicit: a matrix may have no rows
    # In a 3-bit file a matrix whose columns are not a multiple of 32 (a rank-24 pair's second
    # half) holds its 3-bit weights two to a byte instead, as 4-bit packing does: the board reads
    # it so (ReadMatrix in chordformer.h).
    three = tripling and w.shape[1] % 32 == 0
    two = packing or (tripling and not three)
    step = 32 if three else 8 if two else 4  # the columns the board's multiply takes at a time
    if w.shape[1] % step: sys.exit(f"{weight_name} has {w.shape[1]} columns, which is not a multiple of {step}")
    last = low_levels.get(weight_name, levels)  # the largest whole number this matrix stores
    fit = fitting or weight_name in low_levels
    scale = (fitted_scale(w, last) if fit else np.abs(w).max(axis=1) / last) if w.shape[1] else np.ones(w.shape[0])  # no columns: an attention module with no heads
    scale[scale == 0] = 1
    if halving: scale = scale.astype(np.float16).astype(np.float64)  # the scale the board will hold: the weights round against it
    wq = np.clip(np.round(w / scale[:, None]), -last, last).astype(np.int8)
    rounded[weight_name] = (wq * scale[:, None]).reshape(weight.shape)
    whole.add(weight_name)
    # A "TCH" file keeps a packed matrix's scale as it is, and chordformer.h divides it by 16 as
    # it widens it (by 32 for 3-bit weights): a 16-bit float of the scale over 16 could fall below
    # the smallest the format holds at full precision.
    if halving: return params(scale) + params(bias, bias_name) + (three_bits(wq) if three else two_a_byte(wq) if two else wq.tobytes() + b"\0" * (-wq.size % 4))
    if three: return floats(scale / 32) + floats(bias) + three_bits(wq)
    if two: return floats(scale / 16) + floats(bias) + two_a_byte(wq)
    return floats(scale) + floats(bias) + wq.tobytes() + b"\0" * (-wq.size % 4)


# Packs 4-bit weights two to a byte, in the order the board's multiply reads them (ApplyLinear
# in chordformer.h): in each group of eight columns, byte k holds column k in its high half
# and column k + 4 in its low half. Masked into the high half of a byte, a weight reads as 16
# times itself, which is why linear() stores the row's scale divided by 16. A row of a
# multiple of 8 columns takes a multiple of 4 bytes, so no padding is needed.
def two_a_byte(wq):
    groups = wq.reshape(wq.shape[0], -1, 2, 4).astype(np.int16)
    return (((groups[:, :, 0, :] & 0xF) << 4) | (groups[:, :, 1, :] & 0xF)).astype(np.uint8).tobytes()


# Packs 3-bit weights (-3 to 3), 32 columns to three 32-bit words, in the order the board's multiply
# reads them (ApplyMatrix in chordformer.h). The 32 columns make eight groups of four; in group g,
# column 4g + k goes in byte k of each word. Words 0, 1 and 2 hold groups 0 and 1, 2 and 3, 4 and 5
# in bits 7 to 5 and 4 to 2 of their bytes; group 6 has its top two bits in bits 1 and 0 of word 0's
# byte and its last bit in bit 1 of word 2's, group 7 the same with word 1 and bit 0 of word 2. Each
# group comes out in the top 3 bits of a byte, 32 times itself, which is why linear() stores the
# row's scale divided by 32. A row of a multiple of 32 columns takes a multiple of 12 bytes.
def three_bits(wq):
    v = (wq.astype(np.int16) & 7).astype(np.uint8).reshape(wq.shape[0], -1, 8, 4)  # row, block of 32, group, byte
    words = [(v[:, :, 0] << 5) | (v[:, :, 1] << 2) | (v[:, :, 6] >> 1),
             (v[:, :, 2] << 5) | (v[:, :, 3] << 2) | (v[:, :, 7] >> 1),
             (v[:, :, 4] << 5) | (v[:, :, 5] << 2) | ((v[:, :, 6] & 1) << 1) | (v[:, :, 7] & 1)]
    return np.stack(words, axis=2).astype(np.uint8).tobytes()  # row, block, word, byte: each word's bytes in order


# How many hidden units a feed-forward module has.
def hidden_units(state, name):
    return rows_of(state, name + ".sequential.1")


# How many channels a block's convolution module has.
def channels(state, name):
    return state[name + ".conv_module.sequential.2.weight"].shape[0]


# How many heads a block's attention module has.
def heads(state, name):
    out = name + ".self_attn.out_proj"
    return (state[out + ".weight"] if out + ".weight" in state else state[out + ".0.weight"]).shape[1] // HEAD_WIDTH


# The rank of a feed-forward module's readout: 0 for one full matrix, else the size of the
# low-rank step between its two matrices (tools/make_models/prune.py --rank).
def readout_rank(state, name):
    down = name + ".sequential.4.0.weight"
    return state[down].shape[0] if down in state else 0


# Packs a feed-forward module: its norm, how many hidden units it has, its readout's rank in a
# low-rank file, and its matrices: in, then the readout, or the readout's down and up matrices.
def feed_forward(state, name):
    if ranking: return norm(state, name + ".sequential.0") + struct.pack("<I", hidden_units(state, name)) + matrix(state, name + ".sequential.1") + matrix(state, name + ".sequential.4")
    rank, readout = readout_rank(state, name), name + ".sequential.4"
    packed = (norm(state, name + ".sequential.0") + struct.pack("<I", hidden_units(state, name))
              + (struct.pack("<I", rank) if low_ranking else b"")
              + linear(state, name + ".sequential.1.weight", name + ".sequential.1.bias"))
    if not rank: return packed + linear(state, readout + ".weight", readout + ".bias")
    if rank % 8 or rank >= WIDTH: sys.exit(f"{readout} has rank {rank}: it must be a multiple of 8 below {WIDTH}")
    return packed + linear(state, readout + ".0.weight", readout + ".0.bias") + linear(state, readout + ".1.weight", readout + ".1.bias")


# Packs one block in the order the forward pass uses it. The convolution module's channel
# count comes before its first matrix and the attention's head count before its first matrix.
def block(state, name):
    conv = name + ".conv_module"
    if ranking:
        return (feed_forward(state, name + ".ffn1")
                + norm(state, conv + ".layer_norm") + struct.pack("<I", channels(state, name)) + matrix(state, conv + ".sequential.0")
                + params(state[conv + ".sequential.2.weight"], conv + ".sequential.2.weight") + params(state[conv + ".sequential.2.bias"], conv + ".sequential.2.bias")
                + norm(state, conv + ".sequential.3") + matrix(state, conv + ".sequential.5")
                + norm(state, name + ".self_attn_layer_norm") + struct.pack("<I", heads(state, name)) + attention_in(state, name)
                + matrix(state, name + ".self_attn.out_proj") + feed_forward(state, name + ".ffn2") + norm(state, name + ".final_layer_norm"))
    return (feed_forward(state, name + ".ffn1")
            + norm(state, conv + ".layer_norm") + struct.pack("<I", channels(state, name))
            + linear(state, conv + ".sequential.0.weight", conv + ".sequential.0.bias")
            + floats(state[conv + ".sequential.2.weight"]) + floats(state[conv + ".sequential.2.bias"])
            + norm(state, conv + ".sequential.3")
            + linear(state, conv + ".sequential.5.weight", conv + ".sequential.5.bias")
            + norm(state, name + ".self_attn_layer_norm") + struct.pack("<I", heads(state, name))
            + linear(state, name + ".self_attn.in_proj_weight", name + ".self_attn.in_proj_bias")
            + linear(state, name + ".self_attn.out_proj.weight", name + ".self_attn.out_proj.bias")
            + feed_forward(state, name + ".ffn2")
            + norm(state, name + ".final_layer_norm"))


# Runs ChordFormer's own decoder on a set of scores. Returns the chords it chooses between, as
# (class wanted from each of the six heads, name), the position in that list of its pick for
# every frame, and its penalty for a change of chord. With a step, each frame's scores stand
# for that many frames of the decoder's own rate.
def decode_with_original(scores, head_sizes, step=1):
    from extractors.xhmm_ismir import XHMMDecoder
    decoder = XHMMDecoder(template_file=str(SOURCE / "data/submission_chord_list.txt"))
    ends, held = np.cumsum(head_sizes), np.repeat(scores, step, axis=0)
    probabilities = [torch.softmax(torch.from_numpy(held[:, end - size:end]), dim=1).numpy() for size, end in zip(head_sizes, ends)]
    names = decoder.decode(probabilities, np.ones(len(held), dtype=np.int8))[::step]
    # The decoder shifts the bass class up by one, so that "same as the root" is class 0. The
    # table stores it shifted.
    chords = [([a[0], a[1] + 1, *a[2:]], name) for a, name in decoder.known_chord_array if all(a[i] < head_sizes[i] for i in range(6))]
    assert [name for _, name in chords] == decoder.get_chord_tag_obs(probabilities)[0]
    position = {name: i for i, (_, name) in enumerate(chords)}
    return chords, np.array([position[name] for name in names], dtype=np.uint16), decoder.diff_trans_penalty


# Writes data.bin and clip_blocks.bin for a model into a folder, with the big matrices'
# weights rounded to that many bits. A model made to read every step-th frame is tested on
# every step-th frame of the test clip. The model is left as it was given.
def export(model, folder, bits=8, step=1, packed=False, half=False, fitted=False, low=None):
    global levels, packing, tripling, low_ranking, ranking, halving, fitting, low_levels
    if packed and bits not in (3, 4): sys.exit("only 4-bit weights can be packed two to a byte, and 3-bit weights 32 to three words")
    levels, halving, fitting, low_levels = 2 ** (bits - 1) - 1, half, fitted, dict(low or {})
    packing, tripling = packed and bits == 4, packed and bits == 3

    # Step 1: run the model on the test clip with its float weights
    model = copy.deepcopy(model)
    features = np.ascontiguousarray(excerpt_features()[::step])
    scores, head_sizes, _ = run_pytorch(model, features)
    print(f"test clip: {len(features)} frames of {features.shape[1]} bins, {scores.shape[1]} scores per frame in heads of {head_sizes}")

    # Step 2: write every weight, in forward order
    rounded.clear(), whole.clear(), real.clear()
    state = {k: v.numpy() for k, v in model.state_dict().items()}
    real.update(state)
    layers = model.chordfor.conformer_layers
    names = [f"chordfor.conformer_layers.{i}" for i in range(len(layers))]
    shape = (len(layers), WIDTH, HIDDEN, HEADS, layers[0].conv_module.sequential[2].kernel_size[0], scores.shape[1])
    ranks = [readout_rank(state, f"{name}.{ffn}") for name in names for ffn in ("ffn1", "ffn2")]
    others = ([f"{n}.{f}.sequential.1" for n in names for f in ("ffn1", "ffn2")] + [f"{n}.conv_module.sequential.{k}" for n in names for k in (0, 5)]
              + [f"{n}.self_attn.out_proj" for n in names] + ["chordfor.output_layer"])
    ranking = half or any(p + ".0.weight" in state for p in others) or any(f"{n}.self_attn.in_proj_down" in state for n in names)
    low_ranking = any(ranks) and not ranking
    if tripling and not ranking: sys.exit("3-bit packed weights are written in \"TCR\" and \"TCH\" files only")
    blob = (b"TCH" if half else b"TCR" if ranking else b"TCL" if low_ranking else b"TCM") + (b"5" if tripling else b"4" if packing else b"3") + struct.pack("<6I", *shape)
    for name in names: blob += block(state, name)
    blob += matrix(state, "chordfor.output_layer") if ranking else linear(state, "chordfor.output_layer.weight", "chordfor.output_layer.bias")
    print(f"model: {len(blob)} bytes, largest sizes (blocks, width, hidden, heads, kernel, scores) = {shape}")
    print(f"  feed-forward hidden units {[hidden_units(state, f'{name}.{ffn}') for name in names for ffn in ('ffn1', 'ffn2')]}, "
          f"convolution channels {[channels(state, name) for name in names]}, attention heads {[heads(state, name) for name in names]}"
          + (f", feed-forward readout ranks {ranks}" if low_ranking else ""))

    # Step 3: run PyTorch again with the rounded weights. The board should match this run closely.
    model.load_state_dict({**model.state_dict(), **{k: torch.from_numpy(v) for k, v in rounded.items()}})
    scores_8bit, _, blocks_8bit = run_pytorch(model, features)
    weights_8bit = sum(rounded[k].size for k in whole)
    print(f"{bits}-bit weights{', two a byte' if packed else ''}: {weights_8bit} of {sum(v.size for k, v in state.items() if k in real)}"
          f"{', the rest as 16-bit floats' if half else ''}. "
          f"Their effect in PyTorch: scores move by at most {np.abs(scores_8bit - scores).max():.4f} on values up to {np.abs(scores).max():.3f}")

    # Step 4: run ChordFormer's own decoder on both sets of scores, and write the chords it chooses between
    chords, picks, penalty = decode_with_original(scores, head_sizes, step)
    _, picks_8bit, _ = decode_with_original(scores_8bit, head_sizes, step)
    table = struct.pack("<I", len(chords)) + struct.pack("<6I", *head_sizes)
    table += b"".join(struct.pack("<6i16s", *wanted, name.encode()) for wanted, name in chords)
    print(f"chords: {len(chords)}, change penalty {penalty}. "
          f"With {bits}-bit weights the original decoder picks the same chord on {(picks == picks_8bit).sum()} of {len(picks)} frames")

    # Step 5: the test clip with both sets of PyTorch answers
    clip = (struct.pack("<I", len(features)) + struct.pack("<6I", *head_sizes) + floats(features) + floats(scores) + floats(scores_8bit)
            + picks.tobytes() + picks_8bit.tobytes())

    # Step 6: write data.bin: a header saying where each part starts and how many frames apart the
    # frames read are, then the parts, each on a 32-byte boundary
    parts, offset, starts = [blob, table, clip], 32, []
    for part in parts:
        starts.append(offset)
        offset += len(part) + (-len(part) % 32)
    header = b"TCD2" + struct.pack("<5I", starts[0], len(blob), starts[1], starts[2], step)
    data = header + b"\0" * (32 - len(header)) + b"".join(part + b"\0" * (-len(part) % 32) for part in parts)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "data.bin").write_bytes(data)
    (folder / "clip_blocks.bin").write_bytes(b"".join(floats(b) for b in blocks_8bit))
    print(f"{folder.relative_to(REPO) if folder.is_relative_to(REPO) else folder}/data.bin: {len(data)} bytes. clip_blocks.bin: {sum(b.size for b in blocks_8bit) * 4} bytes")


if __name__ == "__main__":
    export(load_model(), REPO / "models/full")
