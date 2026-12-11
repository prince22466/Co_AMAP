"""Freely switch several faces at once on the same dual-ranked contact component."""
from autoresearch.temp8.dotty_1.ultra_benchmark.dual_chain import *
from scipy.optimize import milp,LinearConstraint,Bounds
from autoresearch.common.score_official import verify
from autoresearch.temp8.dotty_1.ultra_benchmark.connected import change
def dual_component(i,j,V,viable,u,chain,limit=24):
    diff=np.linalg.norm(V-V[np.arange(len(i)),chain,None],axis=2)
    eligible=np.any((diff>1e-5)&viable,axis=1)
    if not np.any(eligible):return []
    # Start with live dual edges. Expand in the tile graph, preferring other
    # critical edges and closest contacts. Exclude duplicate normal directions.
    orig=np.argsort(-u);seeds=[int(e) for e in orig if u[e]>1e-9 and eligible[e]]
    if not seeds:return []
    picked=[];seen=set()
    for e in seeds:
        if len(picked)>=max(5,limit//2):break
        picked.append(e);seen.update((int(i[e]),int(j[e])))
    rank=sorted(np.flatnonzero(eligible),key=lambda e:(-u[e],int(e)))
    while len(picked)<limit:
        chosen=next((e for e in rank if e not in picked and (i[e] in seen or j[e] in seen)),None)
        if chosen is None:break
        picked.append(int(chosen));seen.update((int(i[chosen]),int(j[chosen])))
    return picked
def joint(p,r,timeout,require=False):
    n=len(p);D=2*n;d=D+1
    key,fx,viable,(i,j,U,sep,H)=fixed_problem(p,r)
    base=fx(key)
    L,q,du=base
    m=len(i)
    hwall=np.repeat(.5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))+PAD,2)
    lo=np.maximum(hwall,p[:,:2].ravel()-r);hi=p[:,:2].ravel()+r
    ld=lo.reshape(-1,2)[j]-hi.reshape(-1,2)[i]
    hd=hi.reshape(-1,2)[j]-lo.reshape(-1,2)[i]
    low_proj=(np.maximum(U,0)*ld[:,None,:]+np.minimum(U,0)*hd[:,None,:]).sum(2)
    maybe=dual_component(i,j,U,viable,du,np.asarray(key))
    # Build exactly one active separator for each pair with switches.
    rows=[];cols=[];val=[];lhs=[];rhs=[];alts=[];flagged=[]
    def add(c,lb,ub=np.inf):
        r0=len(lhs)
        for k,w in c:
            if w:rows.append(r0);cols.append(k);val.append(w)
        lhs.append(lb);rhs.append(ub)
    for k in range(D):add([(D,1),(k,-1)],hwall[k])
    for e,(a,b) in enumerate(zip(i,j)):
        if e not in maybe:
            ks=[key[e]]
        else:
            ks=[key[e]]
            for k in np.flatnonzero(viable[e]):
                if min(np.linalg.norm(U[e,k]-U[e,prev]) for prev in ks)>1e-5:ks.append(k)
        addchoices=[]
        for k in ks:
            x,y=U[e,k];coef=[(2*b,x),(2*b+1,y),(2*a,-x),(2*a+1,-y)]
            M=0.
            if len(ks)>1:
                col=d+len(alts);alts.append((e,k));addchoices.append(col)
                if k!=key[e]:flagged.append(col)
                M=max(0.,H[e]-low_proj[e,k])+1e-9
                coef.append((col,-M))
            add(coef,H[e]-M)
        if addchoices:add([(k,1) for k in addchoices],1,1)
    if require:
        if not len(flagged):return None,base,(i,j,U),key,dict(status=None,support_union=len(maybe),reason='no alternative')
        add([(k,1) for k in flagged],1)
    A=coo_matrix((val,(rows,cols)),shape=(len(lhs),d+len(alts))).tocsc()
    obj=np.zeros(d+len(alts));obj[D]=1.
    res=milp(obj,integrality=np.r_[np.zeros(d),np.ones(len(alts))],
              bounds=Bounds(np.r_[lo,0,np.zeros(len(alts))],np.r_[hi,L+.06,np.ones(len(alts))]),
              constraints=LinearConstraint(A,lhs,rhs),
              options={'time_limit':timeout,'mip_rel_gap':0.,'threads':1,'primal_feasibility_tolerance':1e-8})
    info=dict(status=int(res.status),support_union=len(maybe),binary_choices=len(alts),forced=require)
    if res.x is None:return None,base,(i,j,U),key,info
    kk=list(key)
    for z,b in zip(res.x[d:],alts): 
        if z>.5:kk[b[0]]=b[1]
    sol=fx(kk)
    if sol is None:return None,base,(i,j,U),key,info
    info['joint_lp']=sol[0];info['flips']=int(sum(a!=b for a,b in zip(kk,key)))
    return (kk,sol),base,(i,j,U),key,info
def task(z):
    p,r,force=z;p,L=center(p)
    sol,base,tdat,kk,rec=joint(p,r,1.25,force)
    if sol is None:return rec,None
    key,(L,pp,dual)=sol
    L2,q,steps=refine(pp,tdat,key,widths=(.025,.016,.010,.006,.003,.001,.00035))
    actual,checks=cert(q)
    rec.update(certificate=actual,v20=checks,bbox=L2,refit_steps=steps,geometry_change=change(base[1],q))
    return rec,q
def main():
    pa=argparse.ArgumentParser();pa.add_argument('baseline',type=Path);pa.add_argument('out',type=Path);a=pa.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    b=np.array([[.50,.50,0],[1.55,.55,0],[2.60,.50,0],[1.55,1.56,0]])
    rg,base,_,_,report=joint(b,1.2,2,True)
    base_exact,base_checks=cert(base[1]);exact,checks=cert(rg[1][1])
    assert base_exact>3-1e-8 and exact<2.00001
    report=dict(control=dict(fixed_exact=base_exact,flipped_exact=exact,normal_flip_info=report,fixed_paths=base_checks,flipped_paths=checks),
                baseline_sha256=hashlib.sha256(a.baseline.read_bytes()).hexdigest(),runs=[],offers={})
    save_candidates(a.out/'control.csv',{4:vrows(rg[1][1])})
    original={n:p for n,p in groups(a.baseline) if n in SIZES}
    jobs=[(n,np.asarray(p,float),r,f) for n,p in original.items() for r,f in ((.33,False),(.52,True),(.78,True))]
    offer={}
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for (n,p,r,f),(rec,q) in zip(jobs,pool.map(task,[(p,r,f) for n,p,r,f in jobs])):
            if n not in report.get('original_decimal_v20',{}):
                _,score,L,why=verify((n,original[n]));report.setdefault('original_decimal_v20',{})[n]=dict(side=L,score=score,reason=why)
            L=report['original_decimal_v20'][n]['side'];old=float(L) if L is not None else None
            rec.update(n=n,radius=r,old=old)
            report['runs'].append(rec)
            val=rec.get('certificate')
            if val is not None and old is not None and val<old-1e-8 and (n not in offer or val<offer[n][0]):
                gain=float((old-val)/np.sqrt(n));offer[n]=(val,q)
                report['offers'][n]=dict(side=val,old=old,score_gain=gain)
                save_candidates(a.out/'offers.csv',{m:vrows(x[1]) for m,x in offer.items()})
            print(n,r,f,rec['status'],rec.get('flips'),val,flush=True)
            (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    if not offer:save_candidates(a.out/'offers.csv',{})
if __name__=='__main__':main()
