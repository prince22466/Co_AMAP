"""Symmetry-released confirmation, with paired seeds pooled from both prior arms."""
from run29 import *
def read_pose(b):
    return np.array([[float(r[k]) for k in ('x','y','angle')] for r in csv.DictReader(io.StringIO(b.decode()))])
def jobs(out):
    bases=[]
    for arm in [0,1]:
        bb=(out/f'best_{arm}.csv').read_bytes();p=align(read_pose(bb));p[:,:2]-=length(p)/2
        p[:,2]=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4;bases.append(p)
    rr=np.random.default_rng(413290)
    for it in range(320):
        arm=it%2;p=bases[arm].copy();j=it//2;mode=j%5;d=1+j//5
        a=[.025,.075,.16,.3,.5,.75][(d-1)%6]
        fixed_axis=(j//30)%2==1
        if j>0:
            if mode==0:
                p[:,:2]+=rr.normal(0,a,(29,2));p[:,2]+=rr.normal(0,a*.6,29)
            elif mode==1:
                tilt=np.abs(p[:,2])>.25; p[tilt,2]+=rr.uniform(-a,a,tilt.sum())
                p[tilt,:2]+=rr.normal(0,a,(tilt.sum(),2))
            elif mode==2:
                i=int(rr.integers(29));dxy=p[:,:2]-p[i,:2];group=np.argsort(np.linalg.norm(dxy,axis=1))[:5+j%6]
                az=rr.uniform(-1,1)*2*a;rc=np.array([[np.cos(az),np.sin(az)],[-np.sin(az),np.cos(az)]])
                p[group,:2]=dxy[group]@rc+p[i,:2]+rr.normal(0,a,2);p[group,2]+=az
            elif mode==3:
                ii=int(rr.integers(29));delta=p[:,:2]-p[ii,:2];sel=np.argsort(np.linalg.norm(delta,axis=1))[1:7]
                jj=int(rr.choice(sel));p[[ii,jj],2]=p[[jj,ii],2]
                z=(p[ii,:2]-p[jj,:2]);lr=z@np.array([[0,1],[-1,0]])
                p[ii,:2]+=lr*(a+.2);p[jj,:2]-=lr*(a+.2)
            else:
                # A nonrigid displacement wave along a diagonal bank, plus a
                # corresponding bearing gradient. Candidate walls may move.
                u=rr.normal(size=2);u/=np.linalg.norm(u);v=u@np.array([[0,1],[-1,0]])
                w=np.tanh((p[:,:2]@u-rr.uniform(-1,1))*2)
                p[:,:2]+=(a+.1)*w[:,None]*v;p[:,2]+=a*.6*w
        fixed=np.abs(bases[arm][:,2])<.10 if fixed_axis else np.zeros(29,bool)
        if fixed.any():p[fixed,2]=0.
        yield it,arm,mode,fixed,p
def run(out,mode):
    reg=json.loads((out/'continuation_registration.json').read_text())
    rows=[];best=None
    for it,arm,gen,fix,p in jobs(out):
        q=p.copy();stages=[];bestz=None
        mask=np.ones(q.shape,bool);mask[fix,2]=False
        for L,num in zip(reg['sides'],reg['caps']):
            def obj(x):
                q[mask]=x;f,g,s=ev(q,L,mode);return f,g[mask].copy()
            res=minimize(obj,q[mask],method='L-BFGS-B',jac=True,options={'maxiter':num,'maxfun':num,'ftol':1e-16,'gtol':2e-10,'maxls':24,'maxcor':13})
            q[mask]=res.x;f,g,s=ev(q,L,mode);stages.append([res.nfev,f,s[0],s[1]])
            t=align(q);t[:,:2]+=1e-6;r=refit(t,6.6,.55,clearance=8e-8)
            if r is not None and (bestz is None or r[0]<bestz[0]):bestz=r
        rec=dict(it=it,pooled_source_arm=arm,move=gen,fixed_bearings=int(fix.sum()),stages=stages,hard_side=None if bestz is None else bestz[0])
        if bestz is not None and (best is None or bestz[0]<float(best[0])+2e-6 or bestz[0]<GATE):
            _,z=bestz;bb=serialize(z);v=verify(bb,29)
            if all(x['reason']=='ok' for x in v.values()):
                side=max(DD(x['side']) for x in v.values());rec['v20']=v
                if best is None or side<best[0]:
                    best=(side,it,v,hashlib.sha256(bb).hexdigest());(out/f'continue_best_{mode}.csv').write_bytes(bb)
        rows.append(rec)
        if it%25==0:print(mode,it,str(best[0])[:18] if best is not None else None,flush=True)
    (out/f'continued_{mode}.json').write_text(json.dumps(dict(mode=mode,rows=rows,best=None if best is None else [str(best[0]),*best[1:]],passed=bool(best and best[0]<DD(str(GATE))))))
if __name__=='__main__':
    out=Path(sys.argv[1]);m=sys.argv[2]
    if m=='register':
        bj=list(jobs(out));h=hashlib.sha256(b''.join(p.astype('<f8').tobytes()+fix.tobytes() for it,arm,g,fix,p in bj)).hexdigest()
        r=dict(n=29,start_input_sha256=[hashlib.sha256((out/f'best_{a}.csv').read_bytes()).hexdigest() for a in range(2)],starts=len(bj),seed_sha256=h,sides=[5.949,5.922,5.940445],caps=[160,380,370],notes='No donor or target filesystem reading in the continuation; only two validated first-pass offer CSVs. All 29 centers free and a predetermined subset of axis-bearing pins on alternating batches, equal in both arms. One blind transfer.')
        (out/'continuation_registration.json').write_text(json.dumps(r,indent=2))
    else:run(out,int(m))
