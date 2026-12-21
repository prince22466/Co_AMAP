"""One shared orbital proposal slate, three dispatches, exact lookup budget."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from geodesic import make_bank, merit
from early_templates import nearest_builder
from quantized_pursuit import read_target, fit_block
from unlock_sixth import bill, emit, official, orbit, sha

EPS=1e-12

@dataclass
class Proposal:
    g: int
    name: str
    word: np.ndarray
    orbital: np.ndarray
    lv: np.ndarray
    basis: np.ndarray
    restriction: np.ndarray
    def solve(self, cap):
        e,q=eigh(self.restriction,check_finite=False)
        use=np.flatnonzero(e>0)[-cap:]
        f=q[:,use]*np.sqrt(e[use])
        w=np.zeros((len(self.word),cap)); w[:,:len(use)]=self.lv@f
        return float(np.sum(e[use]**2)),w,f.T@self.basis
    def apply_delta(self, previous, current):
        ap=self.basis@previous.T
        ac=self.basis@current.T
        self.restriction+=ap@ap.T-ac@ac.T

def make_proposal(g,name,words,vec,res,pair):
    l,s,v=np.linalg.svd(pair.feature(vec),full_matrices=False)
    keep=s>max(s[0]*2e-10,1e-14)
    v=v[keep]
    return Proposal(g,name,words.copy(),vec.copy(),l[:,keep]/s[keep],v,v@res@v.T)

def single_row_surrogate(delta,w,x,res):
    """Fixed-weight E2-squared gain for a one-row paired-feature change."""
    v=w@x
    gamma=np.sum(w*w,axis=1)
    d2=np.sum(delta*delta,axis=1)
    v2=np.sum(v*v,axis=1)
    ip=np.sum(delta*v,axis=1)
    rd=delta@res
    cross=4*np.sum(v*rd,axis=1)+2*gamma*np.sum(delta*rd,axis=1)
    correction=2*v2*d2+2*ip**2+4*gamma*ip*d2+gamma**2*d2**2
    return cross-correction

def prepare(archive, t, pair, edges, seed, modes, row_offers):
    a=archive["actual"].copy(); w=archive["w"].copy(); r,b,c=w.shape; n=pair.n
    assert (int(archive["bits"]),int(archive["mask"]),r,b,c)==(6,14,27,23,12)
    np.testing.assert_array_equal(edges,archive['tree_edges'])
    u=orbit(a[n:],edges).reshape(r,b,n)
    np.testing.assert_allclose(u,archive["u"],rtol=0.,atol=5e-14)
    z=w.transpose(0,2,1)@pair.feature(u)
    res=t.copy()
    for block in z:res-=block.T@block
    e2_start=float(np.linalg.norm(res))
    refit(res,w,z,u,pair)
    for k in range(r):
        ids=n+k*b+np.arange(b)
        g_res=res+z[k].T@z[k]
        local=a[ids]
        # Proposal generator and geometry controls inherit the same locks and
        # chart. Named windows split offers when the words straddle 64 rows.
        if k==0: project=nearest_builder(a&14,6,14)
        cand,v,screen=make_bank(local,u[k],g_res,pair,edges,project,ids,modes,
                               seed+k,(.12,.25,.5,1.))
        station=make_proposal(k,"stationary",local,u[k],g_res,pair)
        variants=[station]
        line=ids//64
        masks=[("full",np.ones(b,dtype=bool))]
        if len(np.unique(line))>1:masks.extend((f"window-{j}",line==j) for j in np.unique(line))
        offers=[]
        for name,keep in masks:
            for stride in (1,2):
                flips=keep.copy()
                if stride==2:flips[np.flatnonzero(keep)[1::2]]=False
                offers.append((f"{name}-s{stride}",flips))
        if row_offers:
            d=pair.feature(v)-pair.feature(u[k])
            active=np.flatnonzero(np.any(cand!=local,axis=1))
            pred=single_row_surrogate(d,w[k],z[k],res)
            hits=active[np.argsort(-pred[active],kind="stable")[:row_offers]]
            for j in hits:
                offers.append((f"single-{j}",np.arange(b)==j))
            if len(hits)>=2:offers.append(("paired-top-row",np.isin(np.arange(b),hits[:2])))
        seen={local.tobytes()}
        for name,flips in offers:
            words=np.where(flips[:,None],cand,local)
            if words.tobytes() in seen:continue
            seen.add(words.tobytes())
            vv=np.where(flips[:,None],v,u[k])
            p=make_proposal(k,name,words,vv,g_res,pair)
            variants.append(p)
        yield ((a,w,z,u,res,e2_start) if k==0 else None),variants,int(screen)

def refit(res,w,z,u,pair,reverse=False):
    for g in (reversed(range(len(w))) if reverse else range(len(w))):
        old=z[g].copy();res+=old.T@old
        val,ww,zz=fit_block(res,pair.feature(u[g]),w.shape[2])
        assert val>=merit(old,res)-2e-9
        w[g]=ww;z[g].fill(0.);z[g,:len(zz)]=zz
        res-=zz.T@zz

def card8(words,shape):
    return bill(words,shape,js=(8,))[0]

def choose_key(arm,gain,delta):
    if arm=="ratio":
        # Penalize spending scarce headroom, favor zero/negative-cost offers.
        return (gain/(1+max(delta,0)),gain,-delta)
    return (gain,-delta)

def dispatch(template, common, pair, edges, arm, step_budget):
    from copy import deepcopy
    a,w,z,u,res,base_e2=(x.copy() if isinstance(x,np.ndarray) else x for x in common)
    slate=deepcopy(template)
    r,b,c=w.shape;n=pair.n
    slots=n+b*np.arange(r)[:,None]+np.arange(b)
    visits=[]; affordable_seen=0; budget_reject=0
    current=card8(a,w.shape); baseline_card=current.copy()
    left=list(range(r))
    start=float(np.linalg.norm(res))
    while left and len(visits)<step_budget and arm!="weights":
        scanning=left[:1] if arm=="cyclic" else left
        top=None;top_key=None
        for g in scanning:
            ps=slate[g]
            natural=ps[0].solve(c)[0]
            prev_merit=merit(z[g],res+z[g].T@z[g])
            for p in ps[1:]:
                val,pw,pz=p.solve(c)
                if val<=natural+EPS:continue
                trial=a.copy();trial[slots[g]]=p.word
                ch=card8(trial,w.shape)
                if ch["angle_width"]>128 or ch["angle_T_pass"]>ch["cap_at_lambda52"]:
                    budget_reject+=1;continue
                affordable_seen+=1
                delta=ch["angle_T_pass"]-current["angle_T_pass"]
                key=choose_key(arm,val-natural,delta)
                if top is None or key>top_key:
                    top=(g,p,pw,pz,ch,val-natural,val-prev_merit,delta)
                    top_key=key
        if top is None:
            if arm!="cyclic":break
            left.pop(0)
            continue
        g,p,pw,pz,ch,gain,gain_actual,dt=top
        left.remove(g)
        old=z[g].copy()
        a[slots[g]]=p.word; w[g]=pw; u[g]=p.orbital
        z[g].fill(0.); z[g,:len(pz)]=pz
        prev_error=float(np.vdot(res,res))
        res+=old.T@old-z[g].T@z[g]
        actual=float(np.vdot(res,res))
        np.testing.assert_allclose(prev_error-actual,gain_actual,rtol=0.,atol=7e-10)
        for h in left:
            for pp in slate[h]:pp.apply_delta(old,z[g])
        current=ch
        event=dict(group=g,offer=p.name,gain2_vs_free_weight_refit=gain,
                   gain2_actual=gain_actual,incremental_j8_T=int(dt),
                   resulting_j8_T=ch["angle_T_pass"],resulting_E2_ha=float(np.sqrt(actual)))
        visits.append(event)
    before_refit=float(np.linalg.norm(res))
    refit(res,w,z,u,pair,reverse=True)
    e2_calc=float(np.linalg.norm(res))
    assert e2_calc<=before_refit+2e-10 and before_refit<=start+2e-10
    np.testing.assert_array_equal(a[:n],common[0][:n])
    np.testing.assert_array_equal(a&14,common[0]&14)
    e2,uu=official(a,w,pair,edges,b)
    np.testing.assert_allclose(uu,u,rtol=0.,atol=5e-14)
    np.testing.assert_allclose(e2,e2_calc,rtol=0.,atol=2e-10)
    return dict(arm=arm,start_E2_ha=base_e2,after_prefit_E2_ha=start,before_final_refit_E2_ha=before_refit,
                E2_ha=e2,baseline_J8=baseline_card,resources=bill(a,w.shape),offered_budget_rejects=budget_reject,
                affordable_revaluations=affordable_seen,accepted=visits),(a,w,uu)

def run(args):
    with np.load(args.archive,allow_pickle=False) as dat:d=dict(dat)
    t,pair,edges=read_target(args.source)
    template=[];screen=0
    for com,variants,ns in prepare(d,t,pair,edges,args.seed,args.modes,args.row_offers):
        if com is not None:common=com
        template.append(variants);screen+=ns
    n=pair.n; r,b,c=common[1].shape
    for arm in args.arms:
        rec, (a,w,u)=dispatch(template,common,pair,edges,arm,args.max_accept)
        out=args.out/arm;out.mkdir(parents=True)
        words=a[n:].reshape(r,b,-1)
        dst=out/"diagnostic.npz"
        np.savez_compressed(dst,u=u,w=w,bits=6,words=words,tree_edges=edges,
                            actual=a,templates=a&14,mask=14)
        win=next(card for card in rec["resources"] if card["J"]==8)
        cnt=emit(a,win,out/"exact",args.check)
        rec.update(scope="fixed FeMoCo E2 and exact J8 lookup, no full verifier score",
            source_sha256=sha(args.source),input_sha256=sha(args.archive),archive_sha256=sha(dst),
            modes=args.modes,seed=args.seed,arcs=[.12,.25,.5,1.],max_accept=args.max_accept,
            rows_screened=screen,slate_size=sum(len(p)-1 for p in template),
            emitted_counts=cnt,dirty_word_check="PASS" if args.check else "not_run")
        if args.row_offers:rec["row_offers"]=args.row_offers
        (out/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
        print("Final",arm,rec["E2_ha"],win["angle_T_pass"],"accepts",len(rec["accepted"]),
              "budget rejects",rec["offered_budget_rejects"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--modes",type=int,default=13);p.add_argument("--seed",type=int,default=527032)
    p.add_argument("--row-offers",type=int,default=0)
    p.add_argument("--max-accept",type=int,default=27);p.add_argument("--check",action="store_true")
    p.add_argument("--arms",nargs="+",choices=("weights","cyclic","gain","ratio"),default=("weights","cyclic","gain","ratio"))
    run(p.parse_args())
