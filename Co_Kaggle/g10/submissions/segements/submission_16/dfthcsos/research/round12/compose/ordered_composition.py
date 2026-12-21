"""Fixed FeMoCo R12: compare orders of finite branch refinement and marginal reseeding."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from dfthcsos.verify import evaluate_words
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target, fit_block
from joint_windows import bill, gain, sha, table
from early_templates import nearest_builder
from innovation import make_proposal
from local_branches import optimize
from window_templates import resource_rows
from union_floor import floor


def run(args):
    t,pair,edges=read_target(args.s14)
    with np.load(args.seed,allow_pickle=False) as dat:
        bits=int(dat["bits"]); mask=int(dat["mask"])
        assert (bits,mask)==(5,7)
        w=dat["w"].copy(); tab=dat["templates"].copy()
        words=dat["words"].copy().reshape(*w.shape[:2],pair.n-1)
        np.testing.assert_array_equal(edges,dat["tree_edges"])
    r,b,c=w.shape; n=pair.n
    project=nearest_builder(tab,bits,mask)
    inp,actual,u=table(w,words.reshape(-1,n-1),tab,edges,n)
    np.testing.assert_array_equal(actual&mask,tab)
    packed=pair.feature(u)
    z=w.transpose(0,2,1)@packed
    res=t.copy()
    for x in z:res-=x.T@x
    e2=float(evaluate_words(inp,actual,edges,bits)["error_2"])
    np.testing.assert_allclose(e2,np.linalg.norm(res),atol=2e-10)
    trace=[dict(sweep=0,error_2_ha=e2,forward_t=bill(actual))]
    for s,mode in enumerate(args.schedule,1):
        incumbent=words.copy(),w.copy(),z.copy(),res.copy()
        summary=dict(groups=r,group_reseeds=0,finite_exact_trials=0,finite_switches=0,
                     marginal_projected_rows=0)
        for g in (range(r) if s%2 else reversed(range(r))):
            old=z[g].copy()
            res+=old.T@old
            f=pair.feature(reconstruct_u_vectors(words[g]/16,edges))
            _,ww,x=fit_block(res,f,c)
            assert gain(res,x)+1e-10>=gain(res,old)
            if mode=="F":
                words[g],ww,x,info=optimize(words[g],f,ww,x,res,c,pair,edges,96,24,3,"finite")
                summary["finite_exact_trials"]+=info["tests"]
                summary["finite_switches"]+=info["flips"]
            elif mode=="M":
                proposal,up,_,cnt=make_proposal(words[g],res,pair,edges,bits,project,
                      n+g*b+np.arange(b),13,5,41036+(s-1)*r+g,(),x,0.0,True)
                score,pw,px=fit_block(res,pair.feature(up),c)
                summary["marginal_projected_rows"]+=cnt
                if score>gain(res,x)+1e-12:
                    words[g],ww,x=proposal,pw,px
                    summary["group_reseeds"]+=1
            w[g]=ww
            z[g].fill(0)
            z[g,:len(x)]=x
            res-=x.T@x
        inp,actual,u=table(w,words.reshape(-1,n-1),tab,edges,n)
        np.testing.assert_array_equal(actual&mask,tab)
        e2=float(evaluate_words(inp,actual,edges,bits)["error_2"])
        np.testing.assert_allclose(e2,np.linalg.norm(res),atol=2e-10)
        assert e2<=trace[-1]["error_2_ha"]+1e-10
        forward=bill(actual)
        record=dict(sweep=s,mode=mode,error_2_ha=e2,forward_t=forward,**summary)
        print(json.dumps(record),flush=True)
        if forward>args.cap:
            words,w,z,res=incumbent
            break
        trace.append(record)
    inp,actual,u=table(w,words.reshape(-1,n-1),tab,edges,n)
    np.testing.assert_array_equal(actual&mask,tab)
    cards=resource_rows(actual,bits,w.shape,compile=True)
    assert cards[0]["angle_T_pass"]==bill(actual)<=args.cap
    args.out.mkdir(parents=True,exist_ok=False)
    dst=args.out/"diagnostic.npz"
    np.savez_compressed(dst,u=u,w=w,bits=bits,tree_edges=edges,words=words,actual=actual,
                        templates=tab,mask=mask)
    result=dict(scope="fixed FeMoCo exact words/resources, not a full score",
                schedule=args.schedule,s14_sha256=sha(args.s14),
                start_sha256=sha(args.seed),archive_sha256=sha(dst),cap=args.cap,
                trace=trace,resources=cards,
                frozen_relaxed_floor=floor(actual,edges,bits,r*c,(n,pair.i,pair.j,pair.d,t)))
    (args.out/"receipt.json").write_text(json.dumps(result,indent=2)+"\n")
    print("complete",args.schedule,trace[-1],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--s14",type=Path,required=True)
    p.add_argument("--seed",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--schedule",choices=("MFF","FMF","FFF","WWW"),required=True)
    p.add_argument("--cap",type=int,default=1245)
    run(p.parse_args())
