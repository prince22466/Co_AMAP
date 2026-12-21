"""Exact measured-clean SELECT-copy for compact FeMoCo ANGLE delta tables.

The working register temporarily represents only independent high-address
functions in the low-address ANF coefficients. Compute/output/erase is an exact
XOR oracle even for nonzero word registers; HMR applies only to clean work.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import shutil

import kickmix as km
import numpy as np

from compact_qrom import bit_table
from banked_anf import anf_coefficients, rank_terms
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas, load_angle_words
from dfthcsos.scoreinfra.circuits import SELECTION_REGISTER, word_register


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def basis_columns(table):
    """Return original pivot columns and an exact GF(2) mixing matrix."""
    pivots = {}
    keep = []
    packed = np.packbits(table.T, axis=1, bitorder="little")
    coefficients = []
    for j, r in enumerate(packed):
        v = int.from_bytes(r.tobytes(), "little")
        combo = 0
        while v:
            pivot = v.bit_length()
            if pivot not in pivots:
                rank_bit = 1 << len(keep)
                keep.append(j)
                pivots[pivot] = (v, combo ^ rank_bit)
                combo = rank_bit
                break
            v0, combo0 = pivots[pivot]
            v ^= v0
            combo ^= combo0
        coefficients.append(combo)
    synthesis = np.zeros((len(keep), len(packed)), dtype=bool)
    for j, coeff in enumerate(coefficients):
        synthesis[list(indices(coeff)), j] = True
    return table[:, keep], synthesis


def mask_closure(masks):
    """Closure under a fixed one-bit removal, for reusing computed ANDs."""
    needed = set()
    for m in masks:
        m = int(m)
        while m.bit_count() >= 2 and m not in needed:
            needed.add(m)
            m &= m - 1
    return sorted(needed)


def apply_vector_ccx(b, c1, c2, targets):
    """One Toffoli with CNOT similarity => exact multi-target XOR."""
    if not targets:
        return
    pivot = targets[0]
    if len(targets) > 1:
        rest = km.array(targets[1:])
        b.cx(pivot, rest)
    b.ccx(c1, c2, pivot)
    if len(targets) > 1:
        b.cx(pivot, rest)


def unary(d, bits, anc, b, targets):
    """Compute one XOR table on high address, advancing a single unary flag."""
    def emit(rows, control, depth):
        n = len(rows)
        if n == 1 or np.all(rows == rows[0]):
            if b is None:
                return 0
            subset = [targets[i] for i in np.flatnonzero(rows[0])]
            if subset:
                b.cx(control, km.array(subset))
            return 0
        if n == 2:
            subset = [targets[i] for i in np.flatnonzero(rows[0])] if b is not None else []
            if subset:
                b.cx(control, km.array(subset))
            extra = np.flatnonzero(rows[0] ^ rows[1])
            if b is not None:
                apply_vector_ccx(b, control, bits[depth], [targets[i] for i in extra])
            return int(len(extra) != 0)
        q = anc[depth-1] if b is not None else None
        x = bits[depth] if b is not None else None
        half = n//2
        if b is not None:
            b.x(x)
            b.init_and(control, x, q)
            b.x(x)
        l = emit(rows[:half], q, depth+1)
        if b is not None:
            b.cx(control, q)
        r = emit(rows[half:], q, depth+1)
        if b is not None:
            b.del_and(control, x, q)
        return l+r+1

    if b is not None:
        b.x(bits[0])
    half = len(d)//2
    l = emit(d[:half], bits[0], 1)
    if b is not None:
        b.x(bits[0])
    r = emit(d[half:], bits[0], 1)
    return l+r


@dataclass
class Plan:
    n: int
    ell: int
    width: int
    base_and_diff: np.ndarray
    low_offsets: np.ndarray
    terms: dict
    low_cache: list
    high_anf: np.ndarray
    phase_split: int
    phase_caches: tuple
    workspace: int
    toffoli: int

    @property
    def rank(self):
        return self.high_anf.shape[1]

    @property
    def qubits(self):
        return self.n + self.width + self.workspace


def make_plan(delta, brot, ell):
    rows = bit_table(delta, brot)
    a, d = rows.shape
    n = (a - 1).bit_length()
    if not 1 <= ell < n:
        raise ValueError("use at least one low bit and one high bit")
    H, L = 1 << (n-ell), 1 << ell
    table = np.zeros((H * L, d), dtype=bool)
    table[:a] = rows
    table = table.reshape(H, L, d)
    # Moebius transform only the low index. Each column now denotes one
    # low monomial's coefficient function over high addresses.
    for i in range(ell):
        block = 1 << i
        views = table.reshape(H, -1, 2, block, d)
        views[:,:,1] ^= views[:,:,0]
    base = table[:,0,:]
    diff = table[:,1:,:].copy()
    offset = diff[0].copy()
    diff ^= offset
    columns, synthesis = basis_columns(diff.reshape(H,-1))
    scratch_rank = len(synthesis)
    z = synthesis.reshape(scratch_rank, L-1, d)
    terms = {j+1:list(rank_terms(z[:,j])) for j in range(L-1)}
    low_cache = mask_closure([m for m, ts in terms.items() if ts or np.any(offset[m-1])])
    high_anf = anf_coefficients(columns) if scratch_rank else columns

    # After HMR the differential bank is clear and can store the two
    # halves' monomial caches. Each product then contributes at most CZ.
    half_options = []
    active = np.flatnonzero(high_anf.any(axis=1))
    for k in range(n-ell+1):
        m = (1 << k)-1
        caches = mask_closure(active & m), mask_closure(active >> k)
        half_options.append((sum(map(len,caches)),k,caches))
    phase_cost, phase_split, phase_caches = min(half_options)
    stack = max(0, n-ell-2)
    work = max(scratch_rank + max(stack,len(low_cache)), phase_cost)
    a0 = np.column_stack((base,columns))
    c0 = unary(a0, [None]*(n-ell), None, None, None)
    ccx = c0 + len(low_cache) + sum(map(len,terms.values())) + phase_cost
    return Plan(n, ell, d, a0, offset, terms, low_cache, high_anf, phase_split, phase_caches, work, ccx)


def build_measured(delta, brot, ell, *, plan=None):
    if plan is None:
        plan = make_plan(delta,brot,ell)
    if plan.qubits > 128:
        raise ValueError(f"{plan.qubits} qubits exceed the FeMoCo ANGLE circuit cap")
    b = km.CircuitBuilder()
    selection = b.create_quantum_register(plan.n, SELECTION_REGISTER)
    words = [b.create_quantum_register(brot, word_register(i)) for i in range(delta.shape[1])]
    out = [q for word in words for q in word]
    work = list(b.alloc_qubits(plan.workspace))
    low = list(selection[:ell])
    high = list(selection[ell:])
    bank = work[:plan.rank]
    stack = work[plan.rank:]
    unary(plan.base_and_diff, high[::-1], stack, b, out+bank)

    def preprocess(bits, masks, scratch):
        values = {0:True, **{1<<j:q for j,q in enumerate(bits)}}
        steps = []
        for m,t in zip(masks,scratch):
            one = m & -m
            prev = m ^ one
            triple = values[prev],values[one],t
            b.init_and(*triple)
            values[m] = t
            steps.append(triple)
        return values,steps

    low_terms, low_steps = preprocess(low,plan.low_cache,stack)
    for m, factors in plan.terms.items():
        bias = np.flatnonzero(plan.low_offsets[m-1])
        if len(bias):
            b.cx(low_terms[m],km.array([out[j] for j in bias]))
        for ins, outs in factors:
            pivot = bank[ins[0]]
            others = [bank[i] for i in ins[1:]]
            if others:
                b.cx(km.array(others),pivot)
            apply_vector_ccx(b,low_terms[m],pivot,[out[i] for i in outs])
            if others:
                b.cx(km.array(others),pivot)
    for s in reversed(low_steps):
        b.del_and(*s)
    if plan.rank:
        measured = b.alloc_bits(plan.rank)
        b.hmr(km.array(bank),measured)
        k = plan.phase_split
        ls, rs = plan.phase_caches
        vl, lsteps = preprocess(high[:k],ls,work)
        vr, rsteps = preprocess(high[k:],rs,work[len(ls):])
        phase_mask = (1<<k)-1
        for j in range(plan.rank):
            b.push_condition(measured[j])
            for m in np.flatnonzero(plan.high_anf[:,j]):
                left, right = int(m)&phase_mask,int(m)>>k
                if not left and not right:
                    b.neg()
                else:
                    b.cz(vl[left],vr[right])
            b.pop_condition()
        for s in reversed(lsteps+rsteps):
            b.del_and(*s)
    c = b.finish_circuit()
    if c.operation_statistics().num_toffoli_like != plan.toffoli:
        raise AssertionError("Static planner and emitted circuit Toffolis differ")
    return c


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--brot", type=int, required=True)
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--low-width", type=int, required=True)
    a = p.parse_args()
    words = load_angle_words(a.npz)
    a.out.mkdir(parents=True,exist_ok=False)
    for k,delta in enumerate(batch_deltas(words,a.batch_size)):
        plan = make_plan(delta,a.brot,a.low_width)
        c = build_measured(delta,a.brot,a.low_width,plan=plan)
        c.to_file(a.out/f"angle_k_{k}.kmb",format="kmb")
        print(f"ANGLE_{k}: {c.num_qubits} Q, {plan.toffoli} Toffoli, rank {plan.rank}",flush=True)
    shutil.copyfile(a.npz,a.out/"submission.npz")


if __name__ == "__main__":
    main()
