"""Recheck sign atlas exact support and emit one exact ANGLE dispatch."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from rebase_lookup import emit
from decoded_support import exact_support, floors
from quantized_pursuit import read_target


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    t,pair,edges=read_target(a.s14)
    receipt=json.loads((a.source/"receipt.json").read_text())
    for arm in receipt["arms"]:
        mode=arm["mode"]
        f=a.source/(mode+".npz")
        with np.load(f) as x:
            q=x["actual"]; n=len(edges)+1
            g=exact_support(q[n:],edges,8).reshape(135,7,n)
        d=floors(t,pair.i,pair.j,g)
        arm.pop("support_floor_Ha",None)
        arm.pop("support_count",None)
        arm["exact_support"]=d
        assert hashlib.sha256(f.read_bytes()).hexdigest()==arm["archive_sha256"]
        if mode=="onebit":
            design=arm["best_static_dispatch"]
            slots=emit(q,8,design,a.out/"onebit-exact")
            arm.update(exact_slots=slots,dirty_undo="PASS executed")
        print(mode,d["row_size_histogram"],d["group_coordinates_union"],d["group_exact_support_floor_Ha"],flush=True)
    (a.out/"support-and-lookup.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
