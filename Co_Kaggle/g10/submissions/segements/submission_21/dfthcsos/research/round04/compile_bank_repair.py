"""Clean compilation of an S21 lookup DAG with exact residual correction for spilled products.
All nonlinear controls depend solely on the address and clean ancillas; arbitrary input words are XOR targets only.
"""

import argparse
import functools
import json
import re
import shutil
from pathlib import Path

import kickmix as km
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.circuits import load_circuits

maskpairs = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3)]


def ids(x):
    while x:
        t = x & -x
        yield t.bit_length() - 1
        x ^= t


def xor(sel, vecs):
    y = 0
    for i in ids(sel):
        y ^= vecs[i]
    return y


def bvec(x):
    return int.from_bytes(np.packbits(x, bitorder="little").tobytes(), "little")


def compile1(c, k, expected, domain=1219):
    T = []
    dag = []
    piv = {}
    mask = (1 << domain) - 1
    ad = np.arange(domain)

    def addval(val, pair=None):
        rem = val
        comb = 0
        while rem:
            i = rem.bit_length() - 1
            if i not in piv:
                break
            v, s = piv[i]
            rem ^= v
            comb ^= s
        if not rem:
            return comb
        idx = len(T)
        T.append(val)
        dag.append(pair)
        s = 1 << idx
        piv[rem.bit_length() - 1] = rem, comb ^ s
        return s

    one = addval(mask)
    wires = [0] * c.num_qubits
    for i in range(11):
        wires[i] = addval(bvec(ad >> i & 1))

    @functools.lru_cache(maxsize=16384)
    def truth(s):
        return xor(s, T)

    def mul(l, r):
        if l == 0 or r == 0:
            return 0
        return addval(truth(l) & truth(r), (l, r))

    if k:
        for j, (p, b) in enumerate(maskpairs):
            wires[11 + 7 * j + 6] = mul(wires[p], wires[b])
    initial = wires[11:46].copy()
    for line in str(c).splitlines():
        op, *p = line.split()
        if op in ["CX", "CCX", "X", "HMR"]:
            q = [int(x[1:]) for x in p[: {"CX": 2, "CCX": 3, "X": 1, "HMR": 1}[op]]]
            if op == "CX":
                wires[q[1]] ^= wires[q[0]]
            elif op == "CCX":
                wires[q[2]] ^= mul(wires[q[0]], wires[q[1]])
            elif op == "X":
                wires[q[0]] ^= one
            else:
                wires[q[0]] = 0
    O = [x ^ y for x, y in zip(wires[11:46], initial)]
    diff = sum(
        (truth(t) & ((1 << 1219) - 1)) != bvec(expected[:, j // 7] >> (j % 7) & 1)
        for j, t in enumerate(O)
    )
    assert diff == 0, (k, diff)
    active = {i for x in O for i in ids(x)}
    internal = set()
    for i in reversed(range(12, len(dag))):
        if i not in active:
            continue
        l, r = dag[i]
        deps = list(ids(l | r))
        active.update(deps)
        internal.update(j for j in deps if j >= 12)
    leaf = [i for i in active if i >= 12 and i not in internal]
    return dag, O, sorted(internal), leaf


class Solver:
    def __init__(self):
        self.p = {}

    def add(self, t, key):
        while t and t.bit_length() in self.p:
            v, s = self.p[t.bit_length()]
            t ^= v
            key ^= s
        if t:
            self.p[t.bit_length()] = t, key

    def get(self, t):
        val = 0
        while t:
            if t.bit_length() not in self.p:
                raise ValueError("not representable in retained basis")
            v, s = self.p[t.bit_length()]
            t ^= v
            val ^= s
        return val


def emit(c, k, expected, drop=5, domain=1219, simulate=False):
    dag, O, intern, leaves = compile1(c, k, expected, domain)
    if len(intern) != 87:
        raise ValueError("architecture not handled")
    skipped = set(intern[-drop:])
    P = [i for i in intern if i not in skipped]
    assert len(P) <= 82
    # Reconstruct functions of the live, smaller DAG, including the products at the leaves.
    mask = (1 << domain) - 1
    addr = np.arange(domain)
    T = [mask] + [bvec(addr >> j & 1) for j in range(11)]
    for i, pr in enumerate(dag[12:], 12):
        T.append(0 if i in skipped else xor(pr[0], T) & xor(pr[1], T))
    # Compute true outputs, verify all S21 delta bits against the table under the full unpruned extraction.
    dest = np.zeros((len(dag),), dtype=object)
    for j, comb in enumerate(O):
        for i in ids(comb):
            dest[i] = int(dest[i]) | 1 << j
    diff = np.zeros((domain, 35), np.uint8)
    for j, s in enumerate(O):
        val = xor(s, T)
        raw = np.frombuffer(val.to_bytes((domain + 7) // 8, "little"), np.uint8)
        bits = np.unpackbits(raw, bitorder="little")[:domain]
        diff[:, j] = bits ^ ((expected[:, j // 7] >> (j % 7)) & 1)
    low = 4
    L = 1 << low
    H = (domain + L - 1) // L

    def packarr(x):
        return bvec(np.asarray(x, dtype=np.uint8))

    sr = Solver()
    for i in list(range(12)) + P:
        sr.add(T[i], 1 << i)
    # Low selectors against all legal addresses and high assignments. A residual that is repeated across
    # some low classes can share its high chart: Gaussian elimination across each high by output table.
    pat = []
    terms = []
    for lo in range(L):
        rows = diff[lo::L]
        hs = rows.shape[0]
        if not np.any(rows):
            continue
        # Alias the unreachable high stripe to zero. high functions usually span the entire 77 rows.
        # Each high output basis vector is evaluated from the retained bank over the whole address domain.
        ls = sr.get(packarr((addr % L) == lo))
        fix = Solver()
        ti = []
        restricted = Solver()
        positions = range(lo, domain, L)
        for i in list(range(12)) + P:
            restricted.add(
                sum(((T[i] >> u) & 1) << v for v, u in enumerate(positions)), 1 << i
            )
        for j in range(35):
            h = np.zeros(H, np.uint8)
            h[:hs] = rows[:, j]
            if not np.any(h):
                continue
            hval = packarr(h)
            try:
                inds = fix.get(hval)
            except ValueError:
                r = restricted.get(hval)
                i = len(ti)
                ti.append([r, 0])
                fix.add(hval, 1 << i)
                inds = 1 << i
            for i in ids(inds):
                ti[i][1] |= 1 << j
        for r, out in ti:
            terms.append((ls, r, out))
        pat.append([lo, len(ti), int(np.any(rows, axis=1).sum())])
    if simulate:
        return len(P), len(leaves), pat
    b = km.CircuitBuilder()
    q = list(b.create_quantum_register(11, "selection"))
    z = [x for j in range(5) for x in b.create_quantum_register(7, f"word_{j}")]
    bases = {i + 1: s for i, s in enumerate(q)}

    def affine_gate(l, r, op):
        # Reversible Clifford change of two existing independent linear forms into physical control qubits.
        # Offsets and all gates are undone after op. Source bank is restored, no temporary qubits.
        lm = l & ~1
        rm = r & ~1
        if not lm or not rm or lm == rm:
            return None
        i = next((x for x in ids(lm) if not ((rm >> x) & 1)), None)
        if i is None:
            return affine_gate(r, l, op)
        j = next(ids(rm))
        seq = []

        def add(v, w):
            if v == 0:
                b.x(w)
                seq.append((0, w))
            else:
                b.cx(bases[v], w)
                seq.append((v, w))

        for v in ids(l ^ (1 << i)):
            add(v, bases[i])
        for v in ids(r ^ (1 << j)):
            add(v, bases[j])
        op(bases[i], bases[j])
        for v, w in reversed(seq):
            if v == 0:
                b.x(w)
            else:
                b.cx(bases[v], w)
        return True

    def lin(l, out):
        for j in ids(out):
            for i in ids(l):
                if i:
                    b.cx(bases[i], z[j])
                else:
                    b.x(z[j])

    def product(l, r, out=None, init=None, clear=False):
        if not out and init is None:
            return
        lm = l & ~1
        rm = r & ~1
        if not lm or not rm or lm == rm:
            if not lm:
                val = r if l else 0
            elif not rm:
                val = l if r else 0
            else:
                val = l if l == r else 0
            if init is None:
                lin(val, out)
            else:
                # This branch can occur after dropping high-degree ancestors; imitate multiplication by a linear form.
                for i in ids(val):
                    if i:
                        b.cx(bases[i], init)
                    else:
                        b.x(init)
            return
        if init is not None:
            affine_gate(
                l,
                r,
                lambda u, v: b.del_and(u, v, init) if clear else b.init_and(u, v, init),
            )
            return
        js = list(ids(out))
        p = js[0]
        for j in js[1:]:
            b.cx(z[p], z[j])
        affine_gate(l, r, lambda u, v: b.ccx(u, v, z[p]))
        for j in reversed(js[1:]):
            b.cx(z[p], z[j])

    ignore = sum(1 << i for i in skipped)
    pr = {}
    for i in P:
        l, r = dag[i]
        l &= ~ignore
        r &= ~ignore
        pr[i] = (l, r)
        tmp = b.alloc_qubits(1)[0]
        product(l, r, init=tmp)
        bases[i] = tmp
    for i in list(range(12)) + P:
        lin(1 << i, int(dest[i]))
    for i in leaves:
        l, r = dag[i]
        product(l & ~ignore, r & ~ignore, int(dest[i]))
    for l, r, o in terms:
        product(l, r, o)
    for i in reversed(P):
        product(*pr[i], init=bases[i], clear=True)
    out = b.finish_circuit()
    assert out.num_qubits <= 128
    return out, pat


def assert_target_independent(circuit):
    """Prove the source ANGLE_0 acts by address-only translation on arbitrary incoming words.
    Propagate symbolic incoming-word coefficients. Clifford target mixing is
    reversible and fine; reject any dependence in an AND control, measurement,
    or phase correction. At exit the original unknown word must pass verbatim.
    """
    initial = [
        (1 << (i - 11)) if 11 <= i < 46 else 0 for i in range(circuit.num_qubits)
    ]
    coefficients = initial.copy()
    for line in str(circuit).splitlines():
        p = line.split()
        op = p[0]
        q = [int(s[1:]) for s in p[1:] if re.fullmatch(r"q[0-9]+", s)]
        if op == "CX":
            coefficients[q[1]] ^= coefficients[q[0]]
        elif op == "CCX":
            if any(coefficients[u] for u in q[:2]):
                raise ValueError("input-dependent AND")
        elif op in ("Z", "CZ", "HMR"):
            if any(coefficients[u] for u in q):
                raise ValueError("input-dependent phase or measurement")
        elif op not in ("APPEND_TO_REGISTER", "REGISTER", "X"):
            raise ValueError(f"unsupported operation: {op}")
    if coefficients != initial:
        raise ValueError("incoming words not translated by XOR")


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument(
        "--candidate", type=Path, required=True, help="Pinned S21 input folder"
    )
    a.add_argument(
        "--fallback",
        type=Path,
        required=True,
        help="Exact source-compiled J=5 quotient family on the same S21 NPZ",
    )
    a.add_argument("--out", type=Path, required=True, help="New or empty destination")
    args = a.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if any(args.out.iterdir()):
        a.error("output directory must be empty")
    if (args.candidate / "submission.npz").read_bytes() != (
        args.fallback / "submission.npz"
    ).read_bytes():
        a.error("fallback and input NPZ files differ")
    C = load_circuits(args.candidate)
    F = load_circuits(args.fallback)
    with np.load(args.candidate / "submission.npz", allow_pickle=False) as data:
        words = data["angle_words"]
    if words.shape != (1219, 75) or len(C) != 15 or len(F) != 15:
        a.error("expected pinned S21 shape and J=5")
    D = batch_deltas(words, 5)
    shutil.copyfile(args.candidate / "submission.npz", args.out / "submission.npz")
    counts = []
    for k, c in enumerate(C):
        if k == 0:
            assert_target_independent(c)
            n = c
            msg = "supplied exact 0"
        elif k in (1, 5, 7, 11):
            n = F[k]
            msg = "fresh quotient fallback"
        else:
            n, pat = emit(c, k, D[k], drop=5)
            msg = {"spilled": 5, "patch_low_rows": pat}
        n.to_file(args.out / f"angle_k_{k}.kmb", format="kmb")
        counts.append(
            {
                "circuit": k,
                "qubits": n.num_qubits,
                "toffoli_like": n.operation_statistics().num_toffoli_like,
                "method": msg,
            }
        )
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
