"""Known-answer controls for the affine bank-rank census."""
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from address_palette import palette_envelope,rank_dist


def test_brute_baseline():
    rnd=np.random.default_rng(5914)
    for _ in range(10):
        mats=np.column_stack([np.zeros(4,dtype=int),rnd.integers(0,8,(4,3))]).tolist()
        lower,upper,_,_=palette_envelope(mats)
        exact=min(sum(rank_dist(m,(0,*r)) for m in mats) for r in product(range(8),repeat=3))
        assert lower<=exact<=upper
    print("Pair-rank bounds agree with exhaustive shared baselines on ten small fixtures.")


def test_affine_census(runner):
    n=12
    active=(1<<n)
    low=(1<<64)-1
    quad=[sum((1<<j) for j,(r,c) in enumerate(combinations(range(n),2))
              if (x>>r)&(x>>c)&1) for x in range(active)]
    f=["2",*(f"{x} 0" for x in range(active)),*(f"{x&low} {x>>64}" for x in quad)]
    y=subprocess.run([runner],input="\n".join(f)+"\n",check=True,capture_output=True,text=True)
    t=json.loads(y.stdout)
    assert t[0]["counts_by_max"]==[[2048,4095]] and t[0]["required_rank_T"]==0
    # The pair monomials have derivative a∧v plus constant; the kernel
    # span(v) makes each slope occur exactly once for each direction.
    assert t[1]["counts_by_max"]==[[1,4095]] and t[1]["required_rank_T"]==2047
    print("Affine rank known answers: identity 0 T; pair monomials 2047 T (all 4,095 directions).")


if __name__=="__main__":
    test_brute_baseline()
    test_affine_census(Path(sys.argv[1]))
