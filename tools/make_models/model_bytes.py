"""Where a model file's bytes go: whole-number weights, the floats that go with each matrix (one scale and one
bias per row), norms, the depthwise convolution's taps, and the sizes the file carries. Reads
models/<name>/data.bin the way firmware/common/chordformer.h (LoadModel) does, so it also checks that the
whole model part is accounted for. Also counts the depthwise taps that are exactly zero, which a model
reading every k-th frame can leave behind.

    python -I -B tools/make_models/model_bytes.py MODEL [MODEL ...]
"""
import argparse
import struct
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).absolute().parent.parent.parent
WIDTH, HIDDEN, HEAD_WIDTH, KERNEL, SCORES, BLOCKS = 256, 1024, 16, 31, 100, 4


# One big matrix as the file holds it: what it is ("ffn in", "ffn out", "conv in", "conv out", "attn in",
# "attn out", "output"), its outer sizes, and its rank (0: one matrix; else a low-rank pair, down then up).
@dataclass
class Matrix:
    kind: str
    rows: int
    cols: int
    rank: int

    @property
    def weights(self): return self.rank * (self.rows + self.cols) if self.rank else self.rows * self.cols


# What was read from one model's file.
@dataclass
class Model:
    magic: str                 # "TCM3", "TCM4", "TCL3", "TCL4", "TCR3" to "TCR5", or "TCH3" to "TCH5"
    size: int                  # bytes of the model part of data.bin
    bytes: Counter             # bytes per kind
    matrices: list             # every big matrix, in the order the file holds them
    hidden: list = field(default_factory=list)    # each feed-forward module's hidden units
    channels: list = field(default_factory=list)  # each block's convolution channels
    heads: list = field(default_factory=list)     # each block's attention heads
    zero_taps: int = 0
    taps: int = 0

    @property
    def packed(self): return self.magic[3] == "4"

    @property
    def three(self): return self.magic[3] == "5"  # 3-bit weights, 32 to three words

    @property
    def weights(self): return sum(m.weights for m in self.matrices)


# Walks the model part of a data.bin in the file's order, counting the bytes of each kind into the Model.
class Reader:
    def __init__(self, data, model):
        self.data, self.at, self.model = data, 28, model
        self.low_rank, self.ranked, self.half = model.magic.startswith("TCL"), model.magic[:3] in ("TCR", "TCH"), model.magic.startswith("TCH")

    def take(self, n, kind):
        part = self.data[self.at:self.at + n]
        self.at += n
        self.model.bytes[kind] += n
        return part

    # 32-bit floats, or in a "TCH" file 16-bit floats padded to a multiple of 4 bytes
    def floats(self, n, kind):
        if not self.half: return np.frombuffer(self.take(4 * n, kind), dtype="<f4")
        values = np.frombuffer(self.take(2 * n, kind), dtype="<f2").astype(np.float32)
        self.take(-2 * n % 4, "padding")
        return values

    def size(self):
        return struct.unpack("<I", self.take(4, "sizes and ranks"))[0]

    def norm(self, channels=WIDTH):
        self.floats(2 * channels, "norms")

    def matrix(self, rows, cols):
        self.floats(rows, "row scales")
        self.floats(rows, "row biases")
        # A 3-bit file holds a matrix 3 bits a weight when its columns are a multiple of 32, else two
        # weights a byte
        three = self.model.three and cols % 32 == 0
        weights = rows * cols * 3 // 8 if three else rows * cols // 2 if self.model.packed or self.model.three else rows * cols
        self.take(weights, "weights")
        self.take((weights + 3) // 4 * 4 - weights, "padding")

    def linear(self, kind, rows, cols, rank=None):
        if rank is None: rank = self.size() if self.ranked else 0
        if rank: self.matrix(rank, cols), self.matrix(rows, rank)
        else: self.matrix(rows, cols)
        self.model.matrices.append(Matrix(kind, rows, cols, rank))

    def feed_forward(self):
        self.norm()
        hidden = self.size()
        self.model.hidden.append(hidden)
        rank = self.size() if self.low_rank else None  # a "TCL" file: the readout's rank, 0 for one matrix
        self.linear("ffn in", hidden, WIDTH)
        self.linear("ffn out", WIDTH, hidden, rank)


# A model's data.bin, read as the board reads it.
def model_bytes(name):
    data = (REPO / "models" / name / "data.bin").read_bytes()
    offset, size = struct.unpack("<II", data[4:12])
    part = data[offset:offset + size]
    model = Model(part[:4].decode(), size, Counter(), [])
    reader = Reader(part, model)
    model.bytes["sizes and ranks"] += 28  # the file's name and its six sizes
    kernel = struct.unpack("<6I", part[4:28])[4]  # the depthwise kernel's taps: 31, or fewer (tools/make_models/distill.py --kernel)
    for _ in range(BLOCKS):
        reader.feed_forward()
        reader.norm()
        channels = reader.size()
        model.channels.append(channels)
        reader.linear("conv in", 2 * channels, WIDTH)
        taps = reader.floats(kernel * channels, "depthwise taps")
        model.zero_taps += int((taps == 0).sum())
        model.taps += taps.size
        reader.floats(channels, "depthwise biases")
        reader.norm(channels)
        reader.linear("conv out", WIDTH, channels)
        reader.norm()
        heads = reader.size()
        model.heads.append(heads)
        reader.linear("attn in", 3 * HEAD_WIDTH * heads, WIDTH)
        reader.linear("attn out", WIDTH, HEAD_WIDTH * heads)
        reader.feed_forward()
        reader.norm()
    reader.linear("output", SCORES, WIDTH)
    if reader.at != size: sys.exit(f"{name}: read {reader.at} bytes of a model part of {size}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    kinds = ["weights", "row scales", "row biases", "norms", "depthwise taps", "depthwise biases", "padding", "sizes and ranks"]
    print(f"{'model':62s}{'file':>6s}{'MB':>8s}" + "".join(f"{kind:>17s}" for kind in kinds) + f"{'zero taps':>13s}{'weights per frame':>19s}")
    for name in args.models:
        m = model_bytes(name)
        print(f"{name:62s}{m.magic:>6s}{m.size / 1e6:8.3f}" + "".join(f"{m.bytes[kind] / 1e6:17.4f}" for kind in kinds)
              + f"{m.zero_taps:>6d} of {m.taps:<5d}{m.weights:>14d}")
