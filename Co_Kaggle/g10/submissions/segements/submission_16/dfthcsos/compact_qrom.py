"""Exact FeMoCo ANGLE QROM using prefix recomputation and direct XOR leaves."""
from __future__ import annotations

import argparse
from math import ceil
from pathlib import Path
import shutil

import kickmix as km
import numpy as np

from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas, load_angle_words
from dfthcsos.scoreinfra.circuits import SELECTION_REGISTER, word_register


def bit_table(delta: np.ndarray, brot: int) -> np.ndarray:
    delta = np.asarray(delta)
    if brot < 1:
        raise ValueError("Invalid precision")
    if (delta.ndim != 2 or delta.shape[0] < 2 or delta.shape[1] < 1
        or not np.issubdtype(delta.dtype, np.integer)
        or np.any(delta < 0) or np.any(delta >= (1 << brot))):
        raise ValueError("Out-of-range or ill-shaped delta table")
    return ((delta[..., None].astype(np.uint64) >> np.arange(brot, dtype=np.uint64)) & 1
            ).reshape(delta.shape[0], -1).astype(bool)


def build_compact(delta: np.ndarray, brot: int, prefix_bits: int) -> km.Circuit:
    """Compile the selected table as reversible XOR, with zero padding to 2**n."""
    rows = bit_table(delta, brot)
    a, d = rows.shape
    n = (a - 1).bit_length()
    if not 1 <= prefix_bits <= n:
        raise ValueError("Prefix width must be between 1 and the address width")
    high_width = prefix_bits
    low_width = n - high_width
    use_prefix_flag = high_width > 1
    scratch = max(high_width - 1, (low_width - 1) + int(use_prefix_flag), 0)
    if n + d + scratch > 128:
        raise ValueError(f"{n+d+scratch} qubits exceed the FeMoCo circuit cap")
    full = np.zeros((1 << n, d), dtype=bool)
    full[:a] = rows
    b = km.CircuitBuilder()
    selection = b.create_quantum_register(n, SELECTION_REGISTER)
    public = [
        b.create_quantum_register(brot, word_register(j))
        for j in range(delta.shape[1])
    ]
    outputs = [q for word in public for q in word]
    work = list(b.alloc_qubits(scratch))
    low = [selection[i] for i in reversed(range(low_width))]
    high = [selection[i] for i in reversed(range(low_width, n))]
    low_work = work[:-1] if use_prefix_flag else work

    def toggle(mask: np.ndarray, control) -> None:
        indices = np.flatnonzero(mask)
        if len(indices):
            b.cx(control, km.array([outputs[i] for i in indices]))

    def leaf(mask: np.ndarray, p, bit) -> None:
        indices = np.flatnonzero(mask)
        if not len(indices):
            return
        pivot = outputs[indices[0]]
        fanout = km.array([outputs[i] for i in indices[1:]])
        if len(indices) > 1:
            b.cx(pivot, fanout)
        b.ccx(p, bit, pivot)
        if len(indices) > 1:
            b.cx(pivot, fanout)

    def visit(control, depth: int, start: int, span: int) -> None:
        sub = full[start : start + span]
        if span == 1 or np.all(sub == sub[0]):
            toggle(sub[0], control)
            return
        x = low[depth]
        if span == 2:
            toggle(sub[0], control)
            leaf(sub[0] ^ sub[1], control, x)
            return
        mid = span // 2
        q = low_work[depth]
        b.x(x)
        b.init_and(control, x, q)
        b.x(x)
        visit(q, depth+1, start, mid)
        b.cx(control, q)
        visit(q, depth+1, start+mid, mid)
        b.del_and(control, x, q)

    block = 1 << low_width
    if not use_prefix_flag:
        b.x(high[0])
        visit(high[0], 0, 0, block)
        b.x(high[0])
        visit(high[0], 0, block, block)
        return b.finish_circuit()

    def set_or_erase(flag, controls, erase=False) -> None:
        """XOR a clean conjunction into flag, or erase a known conjunction.

        Intermediate ANDs stay clean outside this helper. The XOR case can
        update a dirty flag (e.g. moving from one Gray prefix to the next).
        """
        p = controls[0]
        if len(controls) == 1:
            if erase:
                b.del_and(p, True, flag)
            else:
                b.cx(p, flag)
            return
        steps = []
        for j in range(len(controls)-2):
            q = low_work[j]
            x = controls[j+1]
            b.init_and(p, x, q)
            steps.append((p, x, q))
            p = q
        if erase:
            b.del_and(p, controls[-1], flag)
        else:
            b.ccx(p, controls[-1], flag)
        for x, y, q in reversed(steps):
            b.del_and(x, y, q)

    # Traverse prefixes in Gray order. Old/new indicators differ exactly on
    # the conjunction of the unchanged prefix bits, so retain one flag across
    # groups without recomputing it from scratch.
    flags = 1 << high_width
    flag = work[-1]
    for x in high:
        b.x(x)
    set_or_erase(flag, high)
    part = 0
    visit(flag, 0, 0, block)
    for i in range(1, flags):
        following = i ^ (i >> 1)
        changed = high_width - (following ^ part).bit_length()
        set_or_erase(flag, high[:changed] + high[changed+1:])
        b.x(high[changed])
        part = following
        if part < ceil(a / block):
            visit(flag, 0, part*block, block)
    set_or_erase(flag, high, erase=True)
    for i, x in enumerate(high):
        if not ((part >> (high_width-1-i)) & 1):
            b.x(x)
    return b.finish_circuit()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14_factorization", type=Path)
    p.add_argument("out", type=Path, help="new directory for the candidate circuit family")
    p.add_argument("--brot", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=9)
    p.add_argument("--prefix-bits", type=int, default=4)
    a = p.parse_args()
    words = load_angle_words(a.s14_factorization)
    if a.out.exists():
        p.error("the output directory must not exist")
    if a.brot < 1 or np.any(words >= (1 << a.brot)):
        p.error("the supplied angle words do not fit the requested precision")
    deltas = batch_deltas(words, a.batch_size)
    a.out.mkdir(parents=True)
    for k, table in enumerate(deltas):
        cir = build_compact(table, a.brot, a.prefix_bits)
        cir.to_file(a.out / f"angle_k_{k}.kmb", format="kmb")
        print(f"ANGLE_{k}: {cir.num_qubits} Q, {cir.operation_statistics().num_toffoli_like} CCX", flush=True)
    shutil.copyfile(a.s14_factorization, a.out / "submission.npz")


if __name__ == "__main__":
    main()
