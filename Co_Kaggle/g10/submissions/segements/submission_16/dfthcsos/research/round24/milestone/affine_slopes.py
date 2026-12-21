"""One-low-bit affine bank sweep for the fixed 12-bit FeMoCo angle table."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from compact_qrom import bit_table
from address_palette import R19_LAMBDA, SCORE_CAP, pack


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("runner",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--J",nargs="+",type=int,default=list(range(8,12)))
    a=p.parse_args()
    words=np.load(a.archive,allow_pickle=False)["angle_words"]
    assert (len(words)-1).bit_length()==12
    cases=[]
    for j in a.J:
        raw=[pack(bit_table(d,10)) for d in batch_deltas(words,j)]
        f=[str(len(raw))]
        for table in raw:
            f.extend(f"{x&((1<<64)-1)} {x>>64}" for x in table)
            f.extend(["0 0"]*((1<<12)-len(table)))
        result=subprocess.run([a.runner],input="\n".join(f)+"\n",text=True,check=True,capture_output=True)
        rs=json.loads(result.stdout)
        for h,x in zip(rs,raw,strict=True):
            f=x+[0]*((1<<12)-len(x))
            v=h["best_direction"]
            d={}
            for i,y in enumerate(f):
                if i<(i^v):
                    z=y^f[i^v]; d[z]=d.get(z,0)+1
            assert h["max_same_slopes"]==max(d.values())
            assert h["required_rank_T"]==(1<<11)-max(d.values())
            assert sum(n for _,n in h["counts_by_max"])==(1<<12)-1
        lower_bound=sum(r["required_rank_T"] for r in rs)
        q=631+10*j
        score_floor=(8480+2*lower_bound)*q*R19_LAMBDA
        assert all(len(set(x))==len(x) and 0 not in x for x in raw)
        assert len(words)>=4096-128
        # A quotient's bank matching may always use a direction ≥128 outside
        # its at-most-six-dimensional low subspace. This shift cannot pair
        # two padded addresses here. Any collisions in the nonzero slopes
        # would weaken the rank argument via the observed maximum M.
        mult=max(x["max_nonzero_slope_multiplicity_v_ge_128"] for x in rs)
        affine_any_cut=[]
        for l in range(2,7):
            distinct=((1<<l)+mult-1)//mult
            min_pair_rank=(distinct-1).bit_length()
            floor=min_pair_rank*(1<<(11-l))*len(rs)
            # If selectors are generated as a dedicated high-only XOR/AND
            # program, its span begins at n_high+1; each new AND can add one
            # function. All 2^n_high flags are linearly independent. This
            # bound is additional only for a separate selector generator.
            h=12-l
            high_layer_floor=((1<<h)-h-1)*len(rs)
            affine_any_cut.append(dict(l=l,min_pair_rank=min_pair_rank,
                lower_T=floor,projected_floor=R19_LAMBDA*q*(8480+2*floor),
                separate_high_selector_T=high_layer_floor,
                floor_with_separate_selector=R19_LAMBDA*q*(8480+2*(floor+high_layer_floor))))
        cases.append(dict(J=j,scored_Q=q,per_pass_lower_bound=lower_bound,
                          projected_cost_floor=score_floor,batches=rs,
                          arbitrary_affine_cut_floors=affine_any_cut))
        print(j,lower_bound,round(score_floor/1e6,5),flush=True)
    a.out.write_text(json.dumps(dict(scope=__doc__,archive_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),
                     milestone_cap=SCORE_CAP,cases=cases),indent=2)+"\n")


if __name__=="__main__":
    main()
