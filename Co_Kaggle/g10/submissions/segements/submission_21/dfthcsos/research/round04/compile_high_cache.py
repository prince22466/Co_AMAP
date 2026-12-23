"""Compile the four 3/8-bit split FeMoCo ANGLE lanes with a bounded changing basis.

Uses the user-linked S21 input as a third-party benchmark. Not a claim of
original ownership of its angle table, factorization, or input circuit DAG.
Each new nonlinear control is independent of every incoming target value.
Exactness and HMR phase witnesses are for the 1,219 contractual addresses.

Build the other eleven circuits with compile_bank_repair.py first. This tool
emits a whole new family, refuses to overwrite a nonempty directory, and never
modifies the scorer. See --help.
"""

import argparse
import json
import random
import shutil
from functools import reduce
from operator import xor
from pathlib import Path
import numpy as np
import kickmix as km
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.circuits import load_circuits
from compile_bank_repair import compile1


def bits(m):
    while m:
        i = m & -m
        yield i.bit_length() - 1
        m ^= i


def group(b):
    return reduce(xor, b, 0)


def val(m, arr):
    return group(arr[i] for i in bits(m))


def solver(A):
    piv = {}
    for j, x in enumerate(A):
        c = 1 << j
        while x and x.bit_length() in piv:
            y, k = piv[x.bit_length()]
            x ^= y
            c ^= k
        if x:
            piv[x.bit_length()] = x, c

    def find(x):
        c = 0
        while x:
            if not x.bit_length() in piv:
                return None
            y, k = piv[x.bit_length()]
            x ^= y
            c ^= k
        return c

    return find


def dedup(seq):
    A = []
    p = {}
    for x in seq:
        y = x
        while y and y.bit_length() in p:
            y ^= p[y.bit_length()]
        if y:
            p[y.bit_length()] = y
            A.append(x)
    return A


def intersect(A, B):
    if not A or not B:
        return []
    p = {}
    C = []
    for j, x in enumerate(A + B):
        c = 1 << j
        while x and x.bit_length() in p:
            y, t = p[x.bit_length()]
            x ^= y
            c ^= t
        if x:
            p[x.bit_length()] = x, c
        else:
            C.append(val(c & ((1 << len(A)) - 1), A))
    return dedup(C)


def intbits(x):
    return int.from_bytes(np.packbits(x, bitorder="little").tobytes(), "little")


class Circuit:
    def __init__(self):
        self.b = km.CircuitBuilder()
        self.pub = list(self.b.create_quantum_register(11, "selection"))
        self.outs = [
            v for j in range(5) for v in self.b.create_quantum_register(7, f"word_{j}")
        ]
        self.work = list(self.b.alloc_qubits(82))
        self.q = self.pub + self.outs + self.work

    def cx(self, i, j):
        self.b.cx(self.q[i], self.q[j])

    def x(self, j):
        self.b.x(self.q[j])

    def add(self, m, t):
        if m & 1:
            self.x(t)
        for i in bits(m >> 1):
            self.cx(i, t)

    def cc(self, l, r, t, mode):
        # Masks include constant bit 0, physical q indexed by bit number minus one.
        if not (l >> 1):
            self.add(r if l else 0, t)
            return
        if not (r >> 1):
            self.add(l if r else 0, t)
            return
        if l >> 1 == r >> 1:
            self.add(l if l == r else 0, t)
            return
        if not ((l >> 1) & ~(r >> 1)):
            l, r = r, l
        p = next(bits((l >> 1) & ~(r >> 1)))
        q = next(bits(r >> 1))
        assert t != q and t != p and not ((l | r) & (2 << t))
        ll = l ^ (2 << p)
        rr = r ^ (2 << q)
        self.add(ll, p)
        self.add(rr, q)
        getattr(self.b, mode)(self.q[p], self.q[q], self.q[t])
        self.add(rr, q)
        self.add(ll, p)

    def basis(self, old, new, qs):
        assert len(old) == len(new)
        n = len(old)
        s = solver(old)
        M = [s(x) for x in new]
        ops = []
        for i in range(n):
            if not ((M[i] >> i) & 1):
                j = next(j for j in range(i + 1, n) if M[j] & (1 << i))
                ops.extend(((i, j), (j, i), (i, j)))
                M[i], M[j] = M[j], M[i]
            for j in range(n):
                if i != j and M[j] & (1 << i):
                    M[j] ^= M[i]
                    ops.append((i, j))
        assert M == [1 << i for i in range(n)]
        for i, j in reversed(ops):
            self.cx(qs[i], qs[j])


class State:
    def alloc(self):
        return self.free.pop()

    def dealloc(self, q):
        self.free.append(q)

    def hmask(self, mask):
        return group(1 << self.hmap[i] for i in bits(mask) if i in self.hmap)

    def phys(self, mask):
        base = group(self.W[i] for i in bits(mask) if i not in self.hmap)
        h = self.hmask(mask)
        if h:
            hm = solver(self.A)(h)
            assert hm is not None, ("absent", hex(h), self.A)
            base ^= group(2 << self.Q[i] for i in bits(hm))
        return base

    def directout(self, t, q):
        for j, m in enumerate(self.O):
            if (m >> t) & 1:
                self.c.add(q, 11 + j)

    def linear2(self, Y, Q, desired):
        base = self.G0 + [val(x, self.G) for x in Y]
        regs = self.G0q + [2 << q for q in Q]
        target = val(desired, self.G)
        inside = solver(base)(target)
        if inside is not None:
            return 0, 0, val(inside, regs)
        for _ in range(1000):
            u = self.rng.getrandbits(len(base))
            ut = val(u, base)
            vals = base + [ut & t for t in base]
            c = solver(vals)(target)
            if c is not None:
                v = c >> len(base)
                w = c & ((1 << len(base)) - 1)
                return val(u, regs), val(v, regs), val(w, regs)
        raise RuntimeError("No one-product representation for exchanged function")

    def insert(self, d):
        l, r, w = self.linear2(self.A, self.Q, d)
        q = self.alloc()
        self.c.cc(l, r, q, "init_and")
        self.c.add(w, q)
        self.A.append(d)
        self.Q.append(q)
        self.moves += 1

    def op(self, t, tag):
        l, r = self.dag[t]
        ll = self.phys(l)
        rr = self.phys(r)
        if tag == "leaf":
            o = [11 + j for j, m in enumerate(self.O) if m & (1 << t)]
            assert o
            for q in o[1:]:
                self.c.cx(o[0], q)
            self.c.cc(ll, rr, o[0], "ccx")
            for q in o[1:]:
                self.c.cx(o[0], q)
        elif tag == "add":
            q = self.alloc()
            self.c.cc(ll, rr, q, "init_and")
            self.W[t] = 2 << q
            self.directout(t, 2 << q)
        else:
            q = self.W.pop(t).bit_length() - 2
            self.c.cc(ll, rr, q, "del_and")
            self.dealloc(q)


class Hard(State):
    def __init__(self, k, graph, mode=None):
        self.k = k
        self.dag, self.O, inter, self.leaf = graph
        a = np.arange(1219)
        self.T = [np.ones(1219, dtype=int)] + [a >> i & 1 for i in range(11)]
        for l, r in self.dag[12:]:
            self.T.append(val(l, self.T) & val(r, self.T))
        L = 8
        self.low = [
            i for i in inter if np.all(self.T[i] == self.T[i][:L][np.arange(1219) % L])
        ]
        self.hi = [
            i for i in inter if np.all(self.T[i] == self.T[i][np.arange(1219) // L * L])
        ]
        self.mix = sorted(set(inter) - set(self.low + self.hi))
        assert not self.mix
        self.hmap = {t: j for j, t in enumerate(self.hi)}
        self.c = Circuit()
        self.G = [intbits(self.T[t][::L]) for t in self.hi]
        self.G0 = [(1 << 153) - 1] + [
            intbits(((np.arange(153) >> i) & 1)) for i in range(8)
        ]
        self.G0q = [1] + [2 << (3 + i) for i in range(8)]
        self.W = {0: 1, **{1 + i: 2 << i for i in range(11)}}
        self.A = []
        self.Q = []
        self.free = list(range(46, 128))
        self.hits = []
        self.rng = random.Random(3109)
        self.moves = 0
        self.cap = 82 - len(self.low)
        for n in range(10, 25):
            b = self.G0 + self.G[:n]
            ta = [b[i] & b[j] for i in range(len(b)) for j in range(i + 1)]
            s = solver(ta)
            if all(s(1 << i) != None for i in range(153)):
                break
        self.nanc = n
        self.anchor = [1 << i for i in range(n)]
        self.csolver = s
        self.cpos = [(i, j) for i in range(len(b)) for j in range(i + 1)]
        self.H = [self.hmask(m) for m in self.O]
        self.ledger = []
        self.mode = mode

    def dep(self, v, q):
        k = len(self.ledger)
        self.ledger.append(v)
        if self.mode is not None:
            for j in self.mode.get(k, []):
                self.c.cx(q, 11 + j)

    def init(self):
        for t, x in self.W.items():
            self.directout(t, x)
        for t in sorted(self.low + self.hi[: self.cap]):
            l, r = self.dag[t]
            q = self.alloc()
            self.c.cc(self.phys(l), self.phys(r), q, "init_and")
            if t in self.low:
                self.W[t] = 2 << q
                self.directout(t, 2 << q)
            else:
                self.A.append(1 << self.hmap[t])
                self.Q.append(q)
                self.dep(self.A[-1], q)

    def insert(self, d):
        super().insert(d)
        self.dep(d, self.Q[-1])

    def drop(self):
        q = self.Q.pop()
        d = self.A.pop()
        assert self.A[: self.nanc] == self.anchor
        c = self.csolver(val(d, self.G))
        assert c is not None
        flag = self.c.b.alloc_bits(1)[0]
        self.c.b.hmr(self.c.q[q], flag)
        self.c.b.push_condition(flag)
        regs = [True] + self.c.pub[3:] + [self.c.q[i] for i in self.Q[: self.nanc]]
        for n in bits(c):
            i, j = self.cpos[n]
            if i == j:
                self.c.b.z(regs[i])
            elif j == 0:
                self.c.b.z(regs[i])
            else:
                self.c.b.cz(regs[i], regs[j])
        self.c.b.pop_condition()
        self.dealloc(q)
        self.moves += 1

    def sw(self, req):
        req = dedup(self.anchor + req)
        cap = self.cap
        assert len(req) <= cap
        dest = dedup(req + self.A)[:cap]
        comm = dedup(self.anchor + intersect(self.A, dest))
        old = dedup(comm + self.A)
        new = dedup(comm + dest)
        self.c.basis(self.A, old, self.Q)
        self.A = old
        for i in range(len(comm), cap):
            self.A[i], self.A[-1] = self.A[-1], self.A[i]
            self.Q[i], self.Q[-1] = self.Q[-1], self.Q[i]
            self.drop()
            self.insert(new[i])
            self.A[i], self.A[-1] = self.A[-1], self.A[i]
            self.Q[i], self.Q[-1] = self.Q[-1], self.Q[i]

    def run(self):
        self.init()
        actions = self.leaf[:]
        requests = [[self.hmask(m) for m in self.dag[t]] for t in actions]
        for ix, (t, dr) in enumerate(zip(actions, requests)):
            req = dedup(self.anchor + dr)
            universe = dedup(self.A + req)
            if len(universe) > self.cap:
                # Linear next-use replacement: keep early future dependencies of the augmented cache.
                ordered = req[:]
                future = self.anchor[:]
                for nextdr in requests[ix + 1 :]:
                    future = dedup(future + nextdr)
                    ordered = dedup(ordered + intersect(universe, future))
                    if len(ordered) >= self.cap:
                        break
                self.sw(ordered[: self.cap])
            self.op(t, "leaf")
            self.hits.append(self.moves)
        hp = solver(self.ledger)
        extra = dedup(v for v in self.H if hp(v) is None)
        if extra:
            self.sw(extra)

        # Ensure every residual linear output has a recorded physical representation:
        # deposit current cache vectors; CNOTs may be written at any point in the true XOR oracle.
        for v, q in zip(self.A, self.Q):
            self.dep(v, q)
        assert all(solver(self.ledger)(v) is not None for v in self.H)
        while len(self.A) > self.nanc:
            self.drop()
        for t in reversed(sorted(self.low + self.hi[: self.nanc])):
            l, r = self.dag[t]
            if t in self.low:
                q = self.W.pop(t).bit_length() - 2
            else:
                self.A.pop()
                q = self.Q.pop()
            self.c.cc(self.phys(l), self.phys(r), q, "del_and")
            self.dealloc(q)
        return self.c.b.finish_circuit()


def build(k, graph):
    # First pass determines which cache entries can each contribute their linear
    # coefficient directly to the dirty word. The same deterministic plan is then
    # replayed with those CNOTs in place; no dirty word is used as an AND input.
    schedule = Hard(k, graph)
    schedule.run()
    representation = solver(schedule.ledger)
    mode = {}
    for j, v in enumerate(schedule.H):
        for i in bits(representation(v)):
            mode.setdefault(i, []).append(j)
    emit = Hard(k, graph, mode)
    circuit = emit.run()
    if emit.ledger != schedule.ledger:
        raise ValueError("two compilation passes disagree")
    return circuit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--candidate",
        required=True,
        type=Path,
        help="unmodified input S21 dfthcsos directory",
    )
    p.add_argument(
        "--fallback",
        required=True,
        type=Path,
        help="full exact family emitted by compile_bank_repair.py",
    )
    p.add_argument(
        "--out",
        required=True,
        type=Path,
        help="new or empty directory for the combined family",
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if any(args.out.iterdir()):
        p.error("output must be empty")
    if (args.candidate / "submission.npz").read_bytes() != (
        args.fallback / "submission.npz"
    ).read_bytes():
        p.error("the two inputs must have identical factorization archives")
    with np.load(args.candidate / "submission.npz", allow_pickle=False) as z:
        words = z["angle_words"]
    if words.shape != (1219, 75):
        p.error("expected 1219 lookup rows and 75 angles")
    base = load_circuits(args.candidate)
    other = load_circuits(args.fallback)
    if len(base) != 15 or len(other) != 15:
        p.error("expected 15 circuits per family")
    d = batch_deltas(words, 5)
    counts = []
    for k in range(15):
        if k in (1, 5, 7, 11):
            c = build(k, compile1(base[k], k, d[k]))
        else:
            c = other[k]
        if c.num_qubits > 128:
            raise ValueError("resource cap exceeded")
        c.to_file(str(args.out / f"angle_k_{k}.kmb"), format="kmb")
        counts.append(
            dict(
                k=k,
                qubits=c.num_qubits,
                toffoli_like=c.operation_statistics().num_toffoli_like,
            )
        )
    shutil.copyfile(args.candidate / "submission.npz", args.out / "submission.npz")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
