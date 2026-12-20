"""Shared-prefix exact algebraic-normal-form compiler for FeMoCo angle words.

Split the address into low and high bits. Each mixed bilinear output is a
matrix over GF(2). A paired rank-one decomposition implements two mixed
terms with one Toffoli and separately XORs their univariate products.
Cache low monomials and visit high-prefix products depth first.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import kickmix as km
from rebasis import rebase
import numpy as np

from compact_qrom import bit_table
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas, load_angle_words
from dfthcsos.scoreinfra.circuits import SELECTION_REGISTER, word_register


def indices(mask):
    while mask:
        lsb = mask & -mask
        yield lsb.bit_length()-1
        mask ^= lsb


def polynomial_product(lhs, rhs):
    result = 0
    right = list(indices(rhs))
    for a in indices(lhs):
        for b in right:
            result ^= 1 << (a | b)
    return result


def rank_terms(matrix):
    """Yield row/column feature lists of an exact GF(2) rank decomposition."""
    m = np.array(matrix, dtype=bool, copy=True)
    for j in range(m.shape[1]):
        active = np.flatnonzero(m[:, j])
        if not len(active):
            continue
        row = np.flatnonzero(m[active[0]])
        yield active, row
        m[np.ix_(active, row)] ^= True


def anf_coefficients(rows):
    n = (len(rows)-1).bit_length()
    f = np.zeros((1 << n, rows.shape[1]), dtype=bool)
    f[:len(rows)] = rows
    for bit in range(n):
        k = 1 << bit
        blocks = f.reshape(-1, 2, k, f.shape[1])
        blocks[:,1] ^= blocks[:,0]
    return f


def output_basis(rows):
    """Replace dependent output functions by CNOT similarities on the word register."""
    reduced = rows.copy()
    basis = {}
    pairs = []
    packed = np.packbits(rows.T, axis=1, bitorder="little")
    for j, r in enumerate(packed):
        v = int.from_bytes(r.tobytes(), "little")
        combo = 1 << j
        while v:
            pivot = v.bit_length()
            if pivot not in basis:
                basis[pivot] = (v, combo)
                break
            v0, combo0 = basis[pivot]
            v ^= v0
            combo ^= combo0
        if not v:
            reduced[:,j] = False
            pairs.extend((i, j) for i in indices(combo ^ (1 << j)))
    return reduced, pairs


def build_local_dfs(delta, brot, low_width, bank_bits, *, compress_output=False):
    rows = bit_table(delta, brot)
    a, d = rows.shape
    n = (a - 1).bit_length()
    if not (1 <= low_width < n and 0 <= bank_bits <= n-low_width):
        raise ValueError("Invalid address split")
    h = n - low_width
    rem = h - bank_bits
    L = 1 << low_width
    M = 1 << rem
    size_low = L - 1 - low_width
    size_hi = (M - 1) + (bank_bits - 1) if bank_bits else M - 1 - rem
    if n+d+size_low+size_hi+2 > 128:
        raise ValueError(f"{n+d+size_low+size_hi+2} qubits exceed the FeMoCo circuit cap")
    rows, pairs = output_basis(rows) if compress_output else (rows, [])
    f = anf_coefficients(rows).reshape(1<<h, L, d)
    b = km.CircuitBuilder()
    selection = b.create_quantum_register(n, SELECTION_REGISTER)
    words = [b.create_quantum_register(brot, word_register(j)) for j in range(delta.shape[1])]
    out = [q for word in words for q in word]
    alo, ahi = list(selection[:low_width]), list(selection[low_width:])
    bank_work = list(b.alloc_qubits(M-1 if bank_bits else M-1-rem))
    prefix_work = list(b.alloc_qubits(max(0,bank_bits-1)))
    low_work = list(b.alloc_qubits(size_low))
    u, v = b.alloc_qubits(2)
    for i, j in pairs:
        b.cx(out[i], out[j])

    def toggle(target, features):
        if features:
            b.cx(km.array(features), target)

    def make_cache(inputs, clean, base=None):
        wires = {} if base is None else {0: base}
        steps = []
        next_wire = iter(clean)
        for mask in range(1, 1 << len(inputs)):
            lsb = mask & -mask
            bit = inputs[lsb.bit_length()-1]
            parent = mask ^ lsb
            if parent == 0 and base is None:
                wires[mask] = bit
            else:
                q = next(next_wire)
                triple = (wires[parent], bit, q)
                b.init_and(*triple)
                steps.append(triple)
                wires[mask] = q
        return wires, steps

    low, low_steps = make_cache(alo, low_work)
    pure_l = [sum(1 << int(i) for i in np.flatnonzero(f[0,:,j])) for j in range(d)]
    def apply_bank(p, base):
        m0 = p << rem
        hi, hi_steps = make_cache(ahi[:rem], bank_work, base)
        # Bank 0 has the all-zero monomial, which belongs to pure low.
        start = 1 if p == 0 else 0
        hs = list(range(start, M))
        # Pure high terms are in the original global basis.
        for j in range(d):
            toggle(out[j], [hi[i] for i in hs if f[m0+i,0,j]])
        mixed, local_steps, _, _ = rebase(f[m0+start:m0+M,1:,:])
        for i,j in local_steps:
            b.cx(out[i],out[j])
        for j in range(d):
            pure_h = 0
            pure_local = 0
            pending = None
            for uu, vv in rank_terms(mixed[:,:,j].T):
                left = sum(1 << (int(i)+1) for i in uu)
                right = sum(1 << (int(i)+start) for i in vv)
                if pending is None:
                    pending = (left,right)
                    continue
                pl, pr = pending
                fs = [low[i] for i in indices(pl)] + [hi[i] for i in indices(right)]
                gs = [low[i] for i in indices(left)] + [hi[i] for i in indices(pr)]
                toggle(u, fs)
                toggle(v, gs)
                b.ccx(u, v, out[j])
                toggle(v, gs)
                toggle(u, fs)
                pure_local ^= polynomial_product(pl, left)
                pure_h ^= polynomial_product(pr, right)
                pending = None
            if pending is not None:
                pl, pr = pending
                fs = [low[i] for i in indices(pl)]
                gs = [hi[i] for i in indices(pr)]
                toggle(u, fs)
                toggle(v, gs)
                b.ccx(u, v, out[j])
                toggle(v, gs)
                toggle(u, fs)
            toggle(out[j], [hi[i] for i in indices(pure_h)])
            toggle(out[j], [low[i] for i in indices(pure_local)])
        for i,j in reversed(local_steps):
            b.cx(out[i],out[j])
        for step in reversed(hi_steps):
            b.del_and(*step)

    # Visit a bit-set from its canonical parent (remove its lowest bit).
    # Uncompute immediately after descendants, so starting workspace is
    # restored and true XOR behavior does not depend on target bits.
    def visit(p, base, remaining, depth):
        apply_bank(p,base)
        for i in range(remaining):
            child = p | (1 << i)
            bit = ahi[rem+i]
            if p==0:
                visit(child,bit,i,0)
            else:
                q = prefix_work[depth]
                b.init_and(base,bit,q)
                visit(child,q,i,depth+1)
                b.del_and(base,bit,q)

    visit(0,None,bank_bits,0)
    for j, p in enumerate(pure_l):
        if p & 1:
            b.x(out[j])
        toggle(out[j], [low[i] for i in indices(p & ~1)])
    for step in reversed(low_steps):
        b.del_and(*step)
    for i, j in reversed(pairs):
        b.cx(out[i], out[j])
    return b.finish_circuit()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("factorization", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--brot", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--low-width", type=int, default=6)
    p.add_argument("--bank-bits", type=int, default=3)
    p.add_argument("--compress-output", action="store_true")
    args = p.parse_args()
    words = load_angle_words(args.factorization)
    args.out.mkdir(parents=True, exist_ok=False)
    for k, delta in enumerate(batch_deltas(words, args.batch_size)):
        c = build_local_dfs(delta, args.brot, args.low_width, args.bank_bits, compress_output=args.compress_output)
        c.to_file(args.out/f"angle_k_{k}.kmb", format="kmb")
        print(f"ANGLE_{k}: {c.num_qubits} Q, {c.operation_statistics().num_toffoli_like} CCX", flush=True)
    shutil.copyfile(args.factorization, args.out/"submission.npz")


if __name__ == "__main__":
    main()
