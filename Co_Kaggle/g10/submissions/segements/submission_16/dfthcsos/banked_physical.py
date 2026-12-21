"""Banked exact algebraic-normal-form compiler for FeMoCo angle words.

Split the address into low and high bits. Each mixed bilinear output is a
matrix over GF(2). A paired rank-one decomposition implements two mixed
terms with one Toffoli and separately XORs their univariate products.
Cache low monomials and an OR-closed bank of high monomials at a time.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import kickmix as km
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


def active_output_basis(rows):
    """Select truth table columns and exact XOR recipes for all other outputs."""
    basis, active, dependent = {}, [], {}
    packed = np.packbits(rows.T,axis=1,bitorder="little")
    for j, bits in enumerate(packed):
        v=int.from_bytes(bits.tobytes(),"little")
        mask=0
        while v:
            top=v.bit_length()-1
            if top not in basis:
                basis[top]=(v,mask^(1<<j))
                active.append(j)
                break
            residue,combination=basis[top]
            v^=residue
            mask^=combination
        else:
            dependent[j]=mask
    return tuple(active),dependent


def build_banked(delta, brot, low_width, bank_bits):
    rows = bit_table(delta, brot)
    a, d = rows.shape
    active, dependent = active_output_basis(rows)
    n = (a - 1).bit_length()
    if not (1 <= low_width < n and 0 <= bank_bits <= n-low_width):
        raise ValueError("Invalid address split")
    h = n - low_width
    rem = h - bank_bits
    L = 1 << low_width
    M = 1 << rem
    size_low = L - 1 - low_width
    size_hi = max(M, bank_bits - 3) if bank_bits else M - 1 - rem
    if n+d+size_low+size_hi+2 > 128:
        raise ValueError(f"{n+d+size_low+size_hi+2} qubits exceed the FeMoCo circuit cap")
    f = anf_coefficients(rows).reshape(1<<h, L, d)
    b = km.CircuitBuilder()
    selection = b.create_quantum_register(n, SELECTION_REGISTER)
    words = [b.create_quantum_register(brot, word_register(j)) for j in range(delta.shape[1])]
    out = [q for word in words for q in word]
    # For arbitrary dirty target z, conjugate the active-column XOR oracles
    # by XOR from each linear basis column into its dependent columns. The
    # original z contributions cancel; only the evaluated deltas remain.
    for j, mask in dependent.items():
        for k in indices(mask):
            b.cx(out[k],out[j])
    alo, ahi = list(selection[:low_width]), list(selection[low_width:])
    bank_work = list(b.alloc_qubits(size_hi))
    low_work = list(b.alloc_qubits(size_low))
    u, v = b.alloc_qubits(2)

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
    pure_l = {j:sum(1 << int(i) for i in np.flatnonzero(f[0,:,j])) for j in active}
    for p in range(1 << bank_bits):
        m0 = p << rem
        inp = [ahi[rem+i] for i in indices(p)]
        prefix_steps = []
        clean_hi = bank_work
        base = None
        if inp:
            if len(inp) == 1:
                base = inp[0]
            else:
                base, *clean_hi = bank_work
                # These temporary helpers are used only before/after the bank;
                # no need to have them live during mixed products.
                prefix = inp[0]
                helper = iter([u,v] + clean_hi)
                for q in inp[1:-1]:
                    prev = prefix
                    prefix = next(helper)
                    prefix_steps.append((prev, q, prefix))
                    b.init_and(*prefix_steps[-1])
                b.init_and(prefix, inp[-1], base)
                for step in reversed(prefix_steps):
                    b.del_and(*step)
        hi, hi_steps = make_cache(ahi[:rem], clean_hi, base)
        # Bank 0 has the all-zero monomial, which belongs to pure low.
        start = 1 if p == 0 else 0
        hs = list(range(start, M))
        for j in active:
            pure_h = sum(1 << i for i in hs if f[m0+i,0,j])
            pending = None
            for uu, vv in rank_terms(f[m0+start:m0+M,1:,j].T):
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
                pure_l[j] ^= polynomial_product(pl, left)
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
        for step in reversed(hi_steps):
            b.del_and(*step)
        if len(inp) > 1:
            for step in prefix_steps:
                b.init_and(*step)
            b.del_and(prefix, inp[-1], base)
            for step in reversed(prefix_steps):
                b.del_and(*step)
    for j, p in pure_l.items():
        if p & 1:
            b.x(out[j])
        toggle(out[j], [low[i] for i in indices(p & ~1)])
    for step in reversed(low_steps):
        b.del_and(*step)
    for j, mask in dependent.items():
        for k in indices(mask):
            b.cx(out[k],out[j])
    return b.finish_circuit()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("factorization", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--brot", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--low-width", type=int, default=6)
    p.add_argument("--bank-bits", type=int, default=3)
    args = p.parse_args()
    words = load_angle_words(args.factorization)
    args.out.mkdir(parents=True, exist_ok=False)
    for k, delta in enumerate(batch_deltas(words, args.batch_size)):
        c = build_banked(delta, args.brot, args.low_width, args.bank_bits)
        c.to_file(args.out/f"angle_k_{k}.kmb", format="kmb")
        print(f"ANGLE_{k}: {c.num_qubits} Q, {c.operation_statistics().num_toffoli_like} CCX", flush=True)
    shutil.copyfile(args.factorization, args.out/"submission.npz")


if __name__ == "__main__":
    main()
