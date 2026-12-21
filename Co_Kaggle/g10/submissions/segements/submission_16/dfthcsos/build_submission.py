"""Reproduce the DFTHC-SOS candidate and score it with the unchanged verifier."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile


def command(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Submission 14 submission.npz")
    parser.add_argument("out", type=Path, help="new directory for ANGLE files and factorization")
    parser.add_argument("--receipt", type=Path, required=True, help="new file for full verifier JSON")
    parser.add_argument("--channels", type=int, default=28)
    parser.add_argument("--brot", type=int, default=12, help="source angle precision")
    parser.add_argument("--refine-angle-bits", type=int, choices=[11])
    parser.add_argument("--refine-cycles", type=int, default=100)
    parser.add_argument("--margin-cycles", type=int, default=0)
    parser.add_argument("--compiler", choices=("gray", "banked", "physical", "banked-basis"), default="gray")
    parser.add_argument("--low-width", type=int, default=6)
    parser.add_argument("--bank-bits", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=9)
    parser.add_argument("--prefix-bits", type=int, default=4)
    parser.add_argument("--sweeps", type=int, default=12)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    if args.out.exists() or args.receipt.exists():
        parser.error("Use a fresh output directory and receipt filename")
    if args.margin_cycles and args.refine_angle_bits is None:
        parser.error("--margin-cycles requires --refine-angle-bits")
    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        projected, rotated, executable = [work / s for s in ("projected.npz", "rotated.npz", "rotate")]
        command(sys.executable, here / "compact_channels.py", args.source, projected,
                "--channels", str(args.channels), "--brot", str(args.brot))
        command(args.cxx, "-O3", "-std=c++20", here / "rotate_offsets.cpp", "-o", executable)
        command(sys.executable, here / "rotate_offsets.py", projected, rotated,
                "--executable", executable, "--sweeps", str(args.sweeps))
        candidate = rotated
        final_bits = args.brot
        if args.refine_angle_bits is not None:
            candidate = work / "refined.npz"
            final_bits = args.refine_angle_bits
            command(sys.executable, here / "research" / "compact_refine.py", rotated, candidate,
                    "--tree", "huff_weighted", "--bits", str(final_bits),
                    "--cycles", str(args.refine_cycles))
            if args.margin_cycles:
                stronger = work / "refined-margin.npz"
                command(sys.executable, here / "research" / "compact_refine.py", candidate, stronger,
                        "--tree", "s14", "--bits", str(final_bits), "--keep-words",
                        "--cycles", str(args.margin_cycles))
                candidate = stronger
        flags = ["--brot", str(final_bits), "--batch-size", str(args.batch_size)]
        if args.compiler in ("physical", "banked-basis"):
            gauged = work / "physical-gauge.npz"
            command(sys.executable, here / "research" / "angle_gauge.py", candidate, gauged,
                    "--bits", str(final_bits))
            loader = "banked_physical.py" if args.compiler == "physical" else "banked_anf.py"
            compression = [] if args.compiler == "physical" else ["--compress-output"]
            command(sys.executable, here / loader, gauged, args.out, *flags,
                    "--low-width", str(args.low_width), "--bank-bits", str(args.bank_bits),
                    *compression)
        elif args.compiler == "banked":
            command(sys.executable, here / "banked_anf.py", candidate, args.out, *flags,
                    "--low-width", str(args.low_width), "--bank-bits", str(args.bank_bits))
        else:
            command(sys.executable, here / "compact_qrom.py", candidate, args.out, *flags,
                    "--prefix-bits", str(args.prefix_bits))
    # No reduced-shot or precomputed-word mode. Recover all words from the
    # actual materialized circuits, including reverse cleanup and phase checks.
    with args.receipt.open("x", encoding="utf-8") as receipt:
        command(sys.executable, "-m", "dfthcsos.verify", args.out, stdout=receipt)


if __name__ == "__main__":
    main()
