"""Fair static wide comparison with ordinary quotient DFS on the literal chart."""
import argparse
import json
from pathlib import Path
import numpy as np
from affine_dense_bank import sha,census,SHAPE,BITS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('skeleton',type=Path);p.add_argument('dedicated',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    d=json.loads(a.dedicated.read_text())
    pin=sha(a.skeleton)
    assert pin==d['archive_sha256']
    with np.load(a.skeleton,allow_pickle=False) as dat:
        options=census(dat['actual'],BITS,SHAPE,wide=True)
    ref=d['best']
    same=next(x for x in options if all(x[k]==ref[k] for k in ('J','L','K')))
    o=dict(scope=__doc__,literal_sha256=pin,same_state_shape=SHAPE,
           dedicated_best=ref,ordinary_best=options[0],ordinary_same_JLK=same,
           comparable_layouts=len(options),both_exact_resources_without_full_score=True)
    a.out.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
    print(o,flush=True)

if __name__=='__main__':main()
