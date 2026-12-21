"""Cross-check mixed rank evaluated in truth and Möbius coordinates."""
import numpy as np
from prefix_dfs import anf_coefficients, rank_terms
from window_exceptions import rank

rng=np.random.default_rng(1284)
for case in range(24):
    left=rng.integers(0,2,(64,case),dtype=np.int64)
    right=rng.integers(0,2,(case,64),dtype=np.int64)
    table=((left@right)&1).astype(bool)
    table ^= rng.integers(0,2,(64,1)).astype(bool)
    table ^= rng.integers(0,2,(1,64)).astype(bool)
    for h in (0,1,63):
        edited=table.copy()
        edited[h]^=rng.integers(0,2,64).astype(bool)
        rows=np.packbits(edited,axis=1,bitorder="little").view("<u8")[:,0].tolist()
        anf=anf_coefficients(edited.reshape(-1,1)).reshape(64,64)[1:,1:]
        n=len(list(rank_terms(anf)))
        assert rank(rows)==n, (case,h)
        old=np.packbits(table,axis=1,bitorder="little").view("<u8")[:,0].tolist()
        assert abs(rank(old)-n)<=1, (case,h)
print("PASS: 72 truth/Möbius checks, including rank-one edits to window zero and the final window")
