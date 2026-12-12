"""Post-hoc articulated sheet, evaluated on exactly the same bank IDs in both arms."""
from experiment import *
from scipy.sparse.csgraph import shortest_path
def parts(p,ids,variant):
    # Only the donor-derived start is used. Locate an interior interface tip
    # with two nearby sheet neighbors and two nearby bank neighbors; choose a
    # connected four-site subpatch adjacent to it, leaving nine core squares.
    I=np.where(ids>=15)[0];A=np.where(ids<15)[0];d=cdist(p[I,:2],p[I,:2]);ad=cdist(p[I,:2],p[A,:2])
    rad=np.maximum(abs(p[I,0]),abs(p[I,1]));ordn=np.argsort(d,axis=1);ed=np.sort(d,axis=1)
    ca=np.sort(ad,axis=1)
    rank=(np.abs(ed[:,2]-1.)+.65*np.abs(ca[:,1]-1.12)+.30*np.maximum(0,1.30-ed[:,3])+.25*np.maximum(0,1.37-ca[:,2])+1.2*np.maximum(0,rad-2.1))
    tip=int(np.argsort(rank)[variant%2])
    # Choose the four tilted sites adjacent to the tip with a weak
    # interface preference. Keep original-label/coordinate order out of ties.
    rng=np.random.default_rng(7700+variant)
    score=d[tip]+.25*ca[:,0]+.06*rng.normal(size=len(I));score[tip]=1e3
    if variant//2:score=-.6*d[tip]+.3*ca[:,0];score[tip]=1e3
    start=int(np.argmin(score));chosen=[start]
    while len(chosen)<4:
        close=d[chosen].min(0);v=.9*close+(.22 if variant//2 else .5)*score;v[chosen+[tip]]=1e3;chosen.append(int(v.argmin()))
    group=np.zeros(29,int);group[I]=1;group[I[chosen]]=2;group[I[tip]]=3
    return group
def starts(out,m):
    z=np.load(out/'shared_seeds.npz')
    for it,(q,si) in enumerate(zip(z['p'][m],z['ids'][m])):
        for var in range(4):
            seed=q.copy();lab=parts(seed,si,var)
            ang=np.median((seed[lab==1,2]+np.pi/4)%(np.pi/2)-np.pi/4)
            base=np.array([0,ang,ang+np.sign(ang)*np.deg2rad(4+3*(var%2)),-ang])
            for k in [1,2,3]:
                inside=lab==k;center=seed[inside,:2].mean(0);a=base[k]-ang
                rc=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
                seed[inside,:2]=(seed[inside,:2]-center)@rc+center
            seed[:,2]=base[lab]
            yield it,var,lab,base,seed
def main(out,m):
    if m=='register':
        count=4*json.loads((out/'registration.json').read_text())['arm_starts']
        r=dict(count=count,variants=4,layout_input='same paired donor-derived bank IDs as main test; no S13 file loaded',patch_sizes=[15,9,4,1],caps=[150,330,300],losses=['area plus guided group bearings','area, independent centers/bearings','SAT, fully released'],sides=[5.99,5.928,5.940447])
        (out/'hinge_registration.json').write_text(json.dumps(r,indent=2));return
    arm=int(m);reg=json.loads((out/'hinge_registration.json').read_text());rr=[];best=None
    for it,var,lab,base,q in starts(out,arm):
        st=[];ini=q.copy();bst=None
        for stage,(L,num) in enumerate(zip(reg['sides'],reg['caps'])):
            if stage==0:
                x=np.r_[q[:,:2].ravel(),base[1:]]
                def obj(x):
                    q[:,:2]=x[:-3].reshape(-1,2);vals=np.r_[0.,x[-3:]];q[:,2]=vals[lab]
                    f,g,s=ev(q,L,1);prior=vals-base;weight=.18
                    return f+weight*np.sum(prior**2),np.r_[g[:,:2].ravel(),[g[lab==k,2].sum()+2*weight*prior[k] for k in [1,2,3]]]
            else:
                x=q.ravel().copy()
                def obj(x):
                    q[:]=x.reshape(-1,3);f,g,s=ev(q,L,int(stage==1));return f,g.ravel().copy()
            res=minimize(obj,x,method='L-BFGS-B',jac=True,options=dict(maxiter=num,maxfun=num,ftol=1e-16,gtol=1e-9,maxls=22));obj(res.x)
            t=align(q);t[:,:2]+=1e-6;r=refit(t,6.6,.6,clearance=8e-8);st.append([res.nfev,None if r is None else r[0]])
            if r is not None and (bst is None or r[0]<bst[0]):bst=r
        rec=dict(it=it,variant=var,stages=st,side=None if bst is None else bst[0])
        if bst is not None and (best is None or bst[0]<float(best[0])+4e-7 or bst[0]<GATE):
            bb=serialize(bst[1]);v=verify(bb,29)
            if all(x['reason']=='ok' for x in v.values()):
                side=max(DD(x['side']) for x in v.values());rec.update(measured=str(side),v20=v)
                if best is None or side<best[0]:
                    best=(side,it,var,v,hashlib.sha256(bb).hexdigest(),stats(bst[1]));(out/f'hinge_best_{arm}.csv').write_bytes(bb)
        rr.append(rec)
        if var==0 and it%30==0:print(arm,it,None if best is None else float(best[0]),flush=True)
    (out/f'hinge_rows_{arm}.json.gz').write_bytes(gzip.compress(json.dumps(rr).encode(),mtime=0));(out/f'hinge_arm_{arm}.json').write_text(json.dumps(dict(best=[str(best[0]),*best[1:]],passed=best[0]<=DD(str(GATE)),evals=sum(s[0] for r in rr for s in r['stages']),starts=len(rr)),indent=2))
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
