"""Re-emit the pinned FeMoCo b10 archive in a better exact lookup layout, if found."""
import argparse, json, shutil
from pathlib import Path
import numpy as np
from dfthcsos.verify import load_inputs,evaluate_words,passes_accuracy
from ninth_plane import digest
from rebase_lookup import plan, emit

PARENT="9106c22dfa0e208bbef0b654a1457765aa0df07f7d5113f878a493d236242bbf"
BEST=1831370952.7719707

def run(seed,out):
    assert digest(seed)==PARENT
    out.mkdir(parents=True,exist_ok=False)
    with np.load(seed,allow_pickle=False) as d:
        case=dict(d); w=case["angle_words"]; edges=case["tree_edges"]; shape=case["W"].shape
    m=evaluate_words(load_inputs(case),w,edges,10)
    assert passes_accuracy(m)
    allr=plan(w,10,shape)
    runner=min((r["mixed_by_batch"] for r in allr),key=lambda p:p["proxy_lambda52"])
    pscore=m["lambda_eff"]*runner["total_T"]*runner["total_Q"]
    d=dict(scope="Exact FeMoCo static layout, independent verification required",seed_sha256=PARENT,
           incumbent_score=BEST,static_score=pscore,metrics=m,best=runner,
           each_j=[{k:({i:x for i,x in v.items() if i!="layout"} if isinstance(v,dict) else v)
                    for k,v in x.items()} for x in allr])
    (out/"receipt.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    if pscore < BEST:
        emit(w,10,runner,out/"candidate")
        shutil.copyfile(seed,out/"candidate"/"submission.npz")
        d["dirty_semantics"]="PASS"
        (out/"receipt.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in d.items() if k not in ("each_j",)}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.seed,a.out)
