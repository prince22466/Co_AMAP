"""Price equal-chemistry zero-weight duplicate widths against exact shape costs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.verify import heuristic_costs
from paired_price import CAP, plans
from oriented_pages import plan

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("physical_receipt",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--widths",type=int,nargs="+",default=[63,64,65,66,69])
    a=p.parse_args()
    dat=dict(np.load(a.archive,allow_pickle=False))
    hs=hashlib.sha256(a.archive.read_bytes()).hexdigest()
    receipt=json.loads(a.physical_receipt.read_text())
    assert receipt["archive_sha256"]==hs and receipt.get("checks",0)>0
    lam=receipt["metrics"]["lambda_eff"]
    r,b,c=dat["w"].shape;n=dat["u"].shape[-1];bits=int(dat["bits"])
    first=dat["actual"][:n]
    table=dat["actual"][n:].reshape(r,b,n-1)
    out={}
    for B in a.widths:
        assert B>=b
        x=np.concatenate((table,np.repeat(table[:,:1],B-b,axis=1)),axis=1)
        w=np.pad(dat["w"],((0,0),(0,B-b),(0,0)))
        tab=np.concatenate((first,x.reshape(-1,n-1)))
        # Every padded coefficient is zero, so adding physical duplicate rays
        # does not change the chemistry, shift, or effective lambda.
        np.testing.assert_allclose(w.sum(axis=1),dat["w"].sum(axis=1),rtol=0.,atol=2.e-14)
        snap=plans(dict(w=w,actual=tab,bits=bits),[4,5,6])[0]
        flex=plan(tab,bits,w.shape,5)
        evals=[]
        for v in (snap,flex):
            record=v.copy()
            record.pop("batches",None)
            record["capacity_at_matched_lambda"]=CAP/lam
            record["prerejection_cost_at_matched_lambda"]=lam*record["cost_TQ"]
            h=heuristic_costs(n,*w.shape,bits)
            record["fixed_T"]=h["toffoli"]
            record["raw_inner_temporary_Q"]=h["inner_state_prep_temporary_qubits"]
            record["allowed_angle_T_pass_at_matched_lambda"]=int((CAP/(lam*record["scored_Q"])-h["toffoli"])/2)
            evals.append(record)
        out[str(B)]=dict(static_fixed_pages=evals[0],static_oriented_pages=evals[1])
        print(B,out[str(B)],flush=True)
    a.out.write_text(json.dumps(dict(seed_sha256=hs,matched_unchanged_lambda=lam,
               scope="Exact shape and compiler static prices for an equal-chemistry duplicate-row counterfactual, not compiled or dirty-verified here.",
               thresholds=out),indent=2)+"\n")

if __name__=="__main__":
    main()
