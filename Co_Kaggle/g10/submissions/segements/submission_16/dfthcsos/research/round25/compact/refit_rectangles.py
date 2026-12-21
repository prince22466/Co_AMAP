"""Variable projection rescoring of structured FeMoCo b6 word moves."""
import argparse
from pathlib import Path
import numpy as np
from dfthcsos.verify import load_inputs,evaluate_words
from rectangles import (
    BITS,LAM,BUDGET,R23,make_controls,propose,objective_geometry,change_loss,
    exact_bill,read_target,digest,reconstruct_u_vectors,fit_union,support_floor,
    union_floor,write,
)


def recolor(tab,move,feat,pair,edges,n):
    col,bit,rows,*_=move
    trial=tab.copy()
    trial[rows,col]^=1<<bit
    rays=reconstruct_u_vectors(trial[rows]/32,edges)
    fs=feat.copy(); fs.reshape(-1,feat.shape[-1])[rows-n]=pair.feature(rays)
    return trial,fs


def arm(a0,w0,t,pair,edges,ctl,method,opt):
    arr=a0.copy(); coeff=w0.copy(); n=pair.n
    history=[]
    tot,price=exact_bill(arr,coeff)
    assert price["proxy_lambda52"]<=BUDGET+1e-8
    for step in range(1,opt.steps+1):
        f,x,E,xe,gr,cu=objective_geometry(arr,coeff,t,pair,edges,n)
        init=float(np.linalg.norm(E))
        cw,control=fit_union(t,f,coeff,1)
        if method=="frozen":
            offers=[]
        else:
            offers=propose(arr,gr,cu,ctl,n,opt.proposals,method)
        changes=[(change_loss(arr,move,coeff,f,x,E,xe,pair,edges,n),i,move)
                  for i,move in enumerate(offers)]
        fixed_improvers=sum(v[0]<0. for v in changes)
        # Refit a mixed shortlist: the exact fixed-weight loss can reject
        # truly useful updated geometry at a stale coefficient vector.
        union={}
        for value in (changes[:opt.screen//2],sorted(changes)[:opt.screen//2]):
            union.update({i:(gain,move) for gain,i,move in value})
        for gain,i,move in changes:
            if len(union)>=opt.screen:break
            union.setdefault(i,(gain,move))
        gains=[]
        for i,(before,move) in union.items():
            trial,fs=recolor(arr,move,f,pair,edges,n)
            ww,tr=fit_union(t,fs,coeff,1)
            gains.append((tr[-1],i,before,move,trial,ww))
        consider=[]; accept=None
        coeff=cw
        for err,idx,before,move,trial,ww in sorted(gains,key=lambda p:p[0]):
            if err>=control[-1]-1.e-7 or len(consider)>=opt.reprice:
                break
            cost,newprice=exact_bill(trial,coeff)
            col,bit,rows,hi,lo=move
            consider.append(dict(proposal_index=idx,col=col,bit=bit,rows=len(rows),T=cost,
                            gain_before_refit_sq=before,after_refit_Ha=err))
            if newprice["proxy_lambda52"]<=BUDGET+1.e-8:
                accept=dict(angle=col,bit=bit,rows=rows.tolist(),high_count=hi,low_count=lo,
                            touched_groups=np.unique((rows-n)//coeff.shape[1]).tolist(),
                            selected_Ha=err)
                arr,coeff,price,tot=trial,ww,newprice,cost
                break
        rec=dict(step=step,E2_initial_Ha=init,frozen_same_arm_Ha=control[-1],
                 fixed_weight_improvers=fixed_improvers,screened=len(gains),
                 best_refitted_Ha=min((p[0] for p in gains),default=control[-1]),
                 refitted_improvers=int(sum(p[0]<control[-1]-1.e-7 for p in gains)),
                 exact_price_checks=consider,T=tot,accepted=accept)
        history.append(rec);print(method,rec,flush=True)
    u=reconstruct_u_vectors(arr[n:]/32,edges).reshape(*coeff.shape[:2],n)
    f=pair.feature(u)
    e2=evaluate_words(load_inputs(dict(U=u,W=coeff,H2_I=coeff.sum(axis=1),H1_I=np.array(0.),
                          Hsym_lower=np.zeros(n*(n+1)//2))),arr,edges,BITS)["error_2"]
    np.testing.assert_array_equal(arr[:n],a0[:n])
    asserr=history[-1]["accepted"]["selected_Ha"] if history[-1]["accepted"] else history[-1]["frozen_same_arm_Ha"]
    np.testing.assert_allclose(e2,asserr,atol=3.e-8,rtol=0.)
    dst=opt.out/f"{method}.npz"
    np.savez_compressed(dst,u=u,w=coeff,bits=np.array(BITS),actual=arr,tree_edges=edges,
                        words=arr[n:].reshape(*coeff.shape[:2],-1))
    u0=reconstruct_u_vectors(a0[n:]/32,edges).reshape(*coeff.shape[:2],n)
    changed=(np.abs(np.sum(u*u0,axis=2)) < 1.-2.e-14)
    return dict(E2_Ha=e2,sha256=digest(dst),history=history,resources=price,
                actual_changed_rows=int(changed.sum()),actual_changed_groups=int(np.any(changed,axis=1).sum()),
                exact_symbolic_floor_Ha=support_floor(t,pair,arr[n:].reshape(*coeff.shape[:2],-1),edges,BITS)[0],
                union_span_floor_Ha=union_floor(t,f),
                fitted_rank=int(np.linalg.matrix_rank((coeff.transpose(0,2,1)@f).reshape(-1,len(t)),tol=1.e-8)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=5)
    p.add_argument("--proposals",type=int,default=40)
    p.add_argument("--screen",type=int,default=10)
    p.add_argument("--reprice",type=int,default=6)
    p.add_argument("--arms",nargs="+",default=["rectangle","scatter","frozen"])
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert digest(a.seed)==R23
    t,pair,_=read_target(a.s14)
    q=np.load(a.seed,allow_pickle=False)
    w=q["w"]; tab=q["actual"].astype(np.int64); edges=q["tree_edges"]
    assert w.shape==(20,31,15) and int(q["bits"])==BITS
    opts=make_controls(len(tab),pair.n)
    out=dict(archive_sha256=R23,s14_sha256=digest(a.s14),scope=__doc__,
             cap_30x=BUDGET,lambda_scenario=LAM,steps=a.steps,screen=a.screen,arms={})
    for name in a.arms:
        out["arms"][name]=arm(tab,w,t,pair,edges,opts,name,a)
        write(a.out/"receipt.json",out)
        print(name,"FINAL",out["arms"][name]["E2_Ha"],out["arms"][name]["resources"]["angle_T_pass"],flush=True)

if __name__=="__main__":
    main()
