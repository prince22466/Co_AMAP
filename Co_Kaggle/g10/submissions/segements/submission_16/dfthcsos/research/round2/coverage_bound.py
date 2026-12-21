"""Two-sided FeMoCo Gram support certificate with a small exhaustive test."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from sparse_shape import pair_target, ERR


def omission_bounds(matrix, eligible):
    """Bounds at each count m of omitted eligible rows/columns.

    Write the squared loss forced by a chosen omitted set U as
    2*sum_{i in U} row_energy(i) - ||matrix[U,U]||_F^2.
    For each row subtract a generous bound on energy in that submatrix:
    its diagonal and the largest m-1 offdiagonal entries among all eligible
    columns. Then take the smallest m resulting per-row costs, dropping
    the constraint that the same set must attain every row maximum.
    """
    sub = matrix[np.ix_(eligible,eligible)]
    row_energy = np.square(matrix[eligible]).sum(axis=1)
    diagonal = np.diag(sub)**2
    sq = np.square(sub)
    np.fill_diagonal(sq, 0)
    accum = np.cumsum(np.sort(sq, axis=1)[:,::-1], axis=1)
    output = np.zeros(len(eligible)+1)
    for m in range(1,len(output)):
        costs = 2*row_energy-diagonal
        if m > 1:
            costs -= accum[:,m-2]
        output[m] = np.partition(costs,m-1)[:m].sum()
    return np.sqrt(np.maximum(output,0))


def check_small():
    rng = np.random.default_rng(4451)
    for _ in range(10):
        a = rng.normal(size=(8,8))
        a = a+a.T
        eligible=np.arange(1,8)
        out=omission_bounds(a,eligible)
        for m in range(1,len(eligible)+1):
            values=[]
            for subset in itertools.combinations(eligible,m):
                idx = np.array(subset)
                omitted = a.copy()
                kept = np.setdiff1d(np.arange(len(a)),idx)
                omitted[np.ix_(kept,kept)] = 0
                values.append(np.linalg.norm(omitted))
            if out[m] > min(values)+1e-12:
                raise ArithmeticError("Invalid omission lower bound")
    return "10 symmetric matrices; all eligible subsets exhausted"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    opt=parser.parse_args()
    test=check_small()
    t,diag,_,_=pair_target()
    eligible=np.flatnonzero(~diag)
    out=omission_bounds(t,eligible)
    first=int(np.flatnonzero(out>ERR)[0])
    # Any member of a larger omitted set has some subset of size first;
    # every such subset already forces residual beyond the allowed gate.
    minimum=len(eligible)-first+1
    r={"scope":"Support certificate for the fixed FeMoCo target, not a result about all circuit geometries.",
       "synthetic_check":test,"e2_limit_ha":ERR,"first_forbidden_omitted_pairs":first,
       "required_covered_pairs":minimum,"lower_bound_at_first_forbidden_ha":float(out[first]),
       "last_not_ruled_out_by_this_bound_ha":float(out[first-1])}
    with opt.out.open("x",encoding="utf-8") as f:
        json.dump(r,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps(r,indent=2))
if __name__=="__main__":
    main()
