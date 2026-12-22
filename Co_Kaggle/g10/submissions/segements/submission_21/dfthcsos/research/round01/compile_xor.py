"""Fresh compilation of fixed FeMoCo angle words via a pruned high-address monomial basis.
Outputs are true XOR oracles on arbitrary input, never using targets as controls for ANDs.
Permitted domain: the actual factorization rows [0,A). No reliance on verifier-specific samples.
"""

from pathlib import Path
import numpy as np
import kickmix as km
import shutil
import argparse
import json
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.circuits import SELECTION_REGISTER, word_register


def ons(m):
    while m:
        i = m & -m
        yield i.bit_length() - 1
        m ^= i


def mul(a, b, lim):
    z = 0
    for i in ons(a):
        for j in ons(b):
            if (i | j) < lim:
                z ^= 1 << (i | j)
    return z


def rec(weights):
    """Eliminate rank one terms in GF(2) matrix (low rows by high columns)."""
    f = weights.copy()
    res = []
    for j in range(f.shape[1]):
        p = np.flatnonzero(f[:, j])
        if len(p):
            u = np.flatnonzero(f[p[0]])
            res.append(
                (sum(1 << (int(i) + 1) for i in p), sum(1 << (int(i) + 1) for i in u))
            )
            f[np.ix_(p, u)] ^= 1
    return res


def build(x, brot=7, low=4):
    if x.ndim != 2 or len(x) < 2:
        raise ValueError("expected at least two rows of angle words")
    A, J = x.shape
    n = (A - 1).bit_length()
    L = 1 << low
    H = (A + L - 1) // L
    if not 0 < low < n or np.any(x < 0) or np.any(x >= 1 << brot):
        raise ValueError("invalid address split or angle outside its bit width")
    rows = ((x[:, :, None] >> np.arange(brot)) & 1).astype(np.uint8).reshape(A, -1)
    m = rows.shape[1]
    # Extend the last partial stripe by the affine interpolation of the first stripe.
    # This preserves low-only and high-only columns even beyond the final real input.
    idx = range(m)
    pairs = []
    tab = np.zeros((1 << n, m), np.uint8)
    tab[:A] = rows
    for i in range(A, H * L):
        tab[i] = rows[H * L - L] ^ rows[i % L] ^ rows[0]
    for b in range(n):
        block = tab.reshape(-1, 2, 1 << b, len(idx))
        block[:, 1] ^= block[:, 0]
    tab = tab.reshape(-1, L, len(idx))[:H]
    # Factor only the interaction tensor. Dependent interaction columns leave at
    # most a low-only XOR high-only function; the generated word oracle uses
    # every one of these residuals, not just an interaction-space approximation.
    piv = {}
    for j in idx:
        v = int.from_bytes(np.packbits(tab[1:, 1:, j].ravel()).tobytes(), "big")
        c = 0
        while v and v.bit_length() in piv:
            t, comb = piv[v.bit_length()]
            v ^= t
            c ^= comb
        if v:
            piv[v.bit_length()] = (v, c ^ (1 << j))
        elif c:
            for i in ons(c):
                pairs.append((i, j))
                tab[:, :, j] ^= tab[:, :, i]
    b = km.CircuitBuilder()
    a = list(b.create_quantum_register(n, SELECTION_REGISTER))
    z = [v for j in range(J) for v in b.create_quantum_register(brot, word_register(j))]
    for i, j in pairs:
        b.cx(z[i], z[j])
    steps = []

    def basis(xs, N):
        ws = {}
        for i in range(1, N):
            l = i & -i
            j = l.bit_length() - 1
            par = i ^ l
            if par:
                q = b.alloc_qubits(1)[0]
                b.init_and(ws[par], xs[j], q)
                steps.append((ws[par], xs[j], q))
                ws[i] = q
            else:
                ws[i] = xs[j]
        return ws

    lo = basis(a[:low], L)
    hi = basis(a[low:], H)
    u, v = b.alloc_qubits(2)

    def xterms(q, ws, mask):
        wires = [ws[i] for i in ons(mask)]
        if wires:
            b.cx(km.array(wires), q)

    for it, j in enumerate(idx):
        f = tab[:, :, it]
        lc = sum(1 << int(i) for i in np.flatnonzero(f[0]))
        hc = sum(1 << int(i) for i in np.flatnonzero(f[:, 0]) if i)
        terms = rec(f[1:, 1:].T)
        for t in range(0, len(terms), 2):
            p, r = terms[t]
            s, tt = terms[t + 1] if t + 1 < len(terms) else (0, 0)
            xterms(u, lo, p)
            xterms(u, hi, tt)
            xterms(v, lo, s)
            xterms(v, hi, r)
            b.ccx(u, v, z[j])
            xterms(u, lo, p)
            xterms(u, hi, tt)
            xterms(v, lo, s)
            xterms(v, hi, r)
            lc ^= mul(p, s, L)
            hc ^= mul(r, tt, H)
        if lc & 1:
            b.x(z[j])
        xterms(z[j], lo, lc & ~1)
        xterms(z[j], hi, hc)
    for it in reversed(steps):
        b.del_and(*it)
    for i, j in reversed(pairs):
        b.cx(z[i], z[j])
    c = b.finish_circuit()
    assert c.num_qubits <= 128, c.num_qubits
    return c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "baseline", type=Path, help="directory containing the supplied submission.npz"
    )
    parser.add_argument("output", type=Path, help="a new or empty output directory")
    args = parser.parse_args()
    src, dst = args.baseline, args.output
    dst.mkdir(parents=True, exist_ok=True)
    if any(dst.iterdir()):
        parser.error("output must be empty")
    with np.load(src / "submission.npz", allow_pickle=False) as data:
        words = data["angle_words"]
    shutil.copyfile(src / "submission.npz", dst / "submission.npz")
    counts = []
    for k, delta in enumerate(batch_deltas(words, 5)):
        circuit = build(delta)
        circuit.to_file(dst / f"angle_k_{k}.kmb", format="kmb")
        counts.append(
            {
                "circuit": k,
                "qubits": circuit.num_qubits,
                "toffoli_like": circuit.operation_statistics().num_toffoli_like,
            }
        )
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
