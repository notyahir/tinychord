"""Writes a distilled model again with other storage settings, from the student's own float weights that
tools/make_models/distill.py keeps in eval/cache/students/<name>.pt.

    $PY -I tools/make_models/reexport.py --rank 32 --matrix-rank 32 --bits 4 --packed --half

With --half, every number other than the big matrices' weights is stored as a 16-bit float (a "TCH" file,
tools/make_models/export_model.py), into models/<name>_half/: the same network, in fewer bytes. Give the model by the
options distill.py trained it with; its shape is built the way distill.py built it, then the kept weights
replace every value. Without --half the model is written as distill.py wrote it, which checks this tool: the
file must come out the same, byte for byte.
"""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # leave the thesis repo and the model folder untouched
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))  # tools/, for its other folders: -I leaves it off the path

import torch

from make_models.export_model import REPO, export, load_model
from make_models.prune import model_name, shrunk_model, with_folded_kernels

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--every", type=int, default=4)
    parser.add_argument("--feed-forward", type=float, default=0.0)
    parser.add_argument("--convolution", type=float, default=0.0)
    parser.add_argument("--heads", type=float, default=0.0)
    parser.add_argument("--no-attention", type=int, nargs="+", default=[])
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--matrix-rank", type=int, default=0)
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--fitted", action="store_true", help="the model was distilled with distill.py --fitted: fit each row's scale the same way")
    parser.add_argument("--low-bits", type=int, default=0, help="the model was distilled with distill.py --low-bits and --low-groups")
    parser.add_argument("--low-groups", nargs="+", default=[])
    parser.add_argument("--half", action="store_true", help="every number other than the big matrices' weights as a 16-bit float")
    parser.add_argument("--fold-norms", action="store_true", help="the model was distilled with distill.py --fold-norms")
    parser.add_argument("--kernel", type=int, default=0, help="the model was distilled with distill.py --kernel")
    parser.add_argument("--pop", type=int, default=0, help="the model was distilled with distill.py --pop")
    parser.add_argument("--cut-kernel", type=int, default=0, help="distilled with 31-tap kernels: cut them to their middle this many taps after loading, with no training (name gets _cut<K>)")
    parser.add_argument("--out", type=Path, help="the folder to write (default models/<name>, with _half for --half)")
    parser.add_argument("--student", help="the kept weights to read (eval/cache/students/<student>.pt), when the model was distilled under another name: "
                                          "a 3-bit model distilled one weight a byte and written now with --packed")
    args = parser.parse_args()
    torch.set_num_threads(4)

    # Step 1: the name distill.py gave the model, and its kept weights
    smaller = args.feed_forward or args.convolution or args.heads or args.no_attention or args.rank or args.matrix_rank
    name = ("distilled_" + (model_name(args.feed_forward, args.convolution, args.heads, no_attention=args.no_attention, rank=args.rank, matrix_rank=args.matrix_rank) + "_" if smaller else "")
            + f"every{args.every}" + (f"_k{args.kernel}" if args.kernel else "") + ("" if args.bits == 8 else f"_{args.bits}bit") + ("_fitted" if args.fitted else "")
            + (f"_{''.join(args.low_groups)}{args.low_bits}" if args.low_bits else "") + ("_foldnorms" if args.fold_norms else "") + (f"_pop{args.pop}" if args.pop else "") + (f"_cut{args.cut_kernel}" if args.cut_kernel else "") + ("_packed" if args.packed else ""))
    kept = REPO / "eval/cache/students" / f"{args.student or name}.pt"
    if not kept.exists(): sys.exit(f"{kept.relative_to(REPO)} does not exist: make it with tools/make_models/distill.py first")

    # Step 2: its shape, as distill.py built it, then its own weights. Only the shape is needed,
    # so the refits that set the starting values are skipped (repair=False keeps the same parts
    # and ranks; the weights replace every value).
    start = shrunk_model(args.feed_forward, args.convolution, args.heads, repair=False, no_attention=args.no_attention, rank=args.rank, matrix_rank=args.matrix_rank)[0] if smaller else load_model()
    student = with_folded_kernels(start, args.every)
    if args.kernel:
        from make_models.distill import cut_kernels
        cut_kernels(student, args.kernel)
    student.load_state_dict(torch.load(kept, map_location="cpu", weights_only=True))
    if args.cut_kernel:
        from make_models.distill import cut_kernels
        cut_kernels(student, args.cut_kernel)
    student.eval()

    # Step 3: write it, with the low-bit groups' matrices as distill.py wrote them
    low = None
    if args.low_bits:
        from make_models.distill import group_of, rounded_names
        low = {n: 2 ** (args.low_bits - 1) - 1 for n in rounded_names(student) if group_of(n) in args.low_groups}
    export(student, args.out or REPO / "models" / (name + ("_half" if args.half else "")), args.bits, args.every, args.packed, half=args.half, fitted=args.fitted, low=low)
