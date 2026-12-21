"""Find and independently emit bounded mixed layouts for fixed FeMoCo charts."""
import argparse, json
from pathlib import Path
import numpy as np
from precision_headroom import best_layout
from rebase_lookup import emit
from unlock_sixth import sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path);p.add_argument("archives",type=Path,nargs="+")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    records=[]
    for f in a.archives:
        with np.load(f,allow_pickle=False) as x:
            words=x["actual"];shape=x["w"].shape
        best,counts=best_layout(words,6,shape)
        stats=emit(words,6,best,a.out/(f.parent.name+"-"+f.stem))
        rec=dict(tag=f.parent.name+"-"+f.stem,archive_sha256=sha(f),shape=shape,
                 configurations=counts,layout=best,exact=stats)
        records.append(rec)
        (a.out/"receipt.json").write_text(json.dumps(records,indent=2)+"\n")
        print(rec["tag"],[(k,best[k]) for k in ("J","angle_T_pass","angle_width","proxy_lambda52","required_lambda_max")],flush=True)

if __name__=="__main__":
    main()
