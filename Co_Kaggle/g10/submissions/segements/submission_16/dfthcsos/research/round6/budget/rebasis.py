"""Per-bank short-rank output CNOT similarities on exact FeMoCo angle words."""
import itertools
import numpy as np


def rank(cols):
    b = {}
    for c in cols:
        while c:
            p = c.bit_length()
            if p not in b:
                b[p] = c
                break
            c ^= b[p]
    return (len(b)+1)//2


def rebase(bank, rounds=2):
    """bank: (high features, low features, output) exact bool coefficient tensor."""
    m, l, d = bank.shape
    packed = np.packbits(bank.transpose(2, 0, 1), axis=-1, bitorder="little")
    widths = packed.shape[-1]
    cols = [tuple(int.from_bytes(a.tobytes(),"little") for a in b) for b in packed]
    ranks = list(map(rank, cols))
    base = sum(ranks)
    steps = []
    for _ in range(rounds):
        changed = False
        for i,j in itertools.combinations(range(d),2):
            if not min(ranks[i],ranks[j]):
                continue
            r = tuple(a^b for a,b in zip(cols[i],cols[j],strict=True))
            c = rank(r)
            dst,src = (i,j) if ranks[i]>=ranks[j] else (j,i)
            if c < ranks[dst]:
                steps.append((src,dst))
                cols[dst],ranks[dst] = r,c
                changed = True
        if not changed:
            break
    # Return the exact transformed polynomial and reversible circuit recipe.
    out = bank.copy()
    for i,j in steps:
        out[:,:,j] ^= out[:,:,i]
    return out,steps,base,sum(ranks)
