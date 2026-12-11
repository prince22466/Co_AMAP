"""Row-register intervention. Optimizer reads only the 28 donor rows; no n29 poses."""
from run29 import *
import gzip, itertools
P=C.CDLL(str(Path(__file__).parent/'phase.so'))
P.phases.argtypes=[ptr,C.c_double,C.c_double,ptr,ptr,C.POINTER(C.c_int)]
def sh(n):
    def go(t,last):
        if t==0:yield ()
        for x in range(min(t,last),0,-1):
            for z in go(t-x,x):yield (x,*z)
    return [s for s in go(n,n) if max(len(s),max(s))<=3]
def control(out):
    # Three lower squares at x=-1,0,1. Two upper squares at x=-1,0;
    # phase 1/2 creates brick contacts and a squared center distance 5/4.
    rows=[];z=np.array([[-1,0,0],[0,0,0],[1,0,0],[-1,1,0],[0,1,0]],float)
    for t in (0.,.5):
        q=z.copy();q[3:,:1]+=t
        rec=verify(serialize(q),5);assert all(r['reason']=='ok' for r in rec.values())
        dx=abs(q[:3,0,None]-q[3:,0]);partial=int(((dx>.01)&(dx<.99)).sum())
        rows.append(dict(upper_relative_phase=t,partial_cross_row_contacts=partial,v20=rec));(out/f'fixture_{int(2*t)}.csv').write_bytes(serialize(q))
    assert [r['partial_cross_row_contacts'] for r in rows]==[0,4]
    return rows
def prepare(src,out):
    out.mkdir(parents=True,exist_ok=True)
    (out/'controls.json').write_text(json.dumps(control(out),indent=2))
    orig,b=read28(src);orig=align(orig);orig[:,:2]-=length(orig)/2;orig=np.r_[orig,[[0,0,-.4]]]
    a=-np.deg2rad(21);L=5.94044;rg=np.random.default_rng(142329)
    Ns=[p for p in itertools.product(range(2,7),repeat=4) if sum(p)==15];ss={k:sh(k) for k in range(2,7)}
    # Full count/row masks are selected by each arm in turn. Both methods get
    # every retained integer-site mask and every other geometric input identically.
    records=[];bankreg=[];cap=[];axis_ok=[];cert=[None,None]
    for h in range(660):
        alloc=Ns[int(rg.integers(len(Ns)))];bank=[]
        for j,k in enumerate(alloc):
            dims=ss[k][int(rg.integers(len(ss[k])))]
            xy=np.array([(x+.5-L/2,y+.5-L/2) for y,w in enumerate(dims) for x in range(w)])
            bank.extend(xy@ROT[j])
        bank=np.ascontiguousarray(bank);bankreg.append(bank)
        bi,bj=np.triu_indices(15,1);valid_bank=bool(np.all(abs(bank[bi]-bank[bj]).max(1)>1-1e-10))
        raw=[]
        for ni in range(8):
            vp=(ni+.5)/8-.5;arr=np.zeros((2,2,14,4));cost=np.zeros((2,2));caps=np.zeros(2,dtype=np.int32)
            P.phases(bank.ctypes.data_as(ptr),a,vp,arr.ctypes.data_as(ptr),cost.ctypes.data_as(ptr),caps.ctypes.data_as(C.POINTER(C.c_int)))
            cap.append(caps.copy());axis_ok.append(valid_bank);raw.append((ni,vp,arr,cost,caps))
            if valid_bank:
                for m in [0,1]:
                    if cert[m] is not None and cert[m][0]>=15+int(caps[m]):continue
                    co,si=np.cos(a),np.sin(a);rot=np.array([[co,si],[-si,co]])
                    tan=np.arange(-5,6)[None,:,None]+(np.arange(20)[None,None,:]+.5)/20-.5
                    norm=np.arange(-4,5)[:,None,None]+vp
                    xx=co*tan-si*norm;yy=si*tan+co*norm
                    pts=np.stack([xx,yy],axis=-1);d=pts[:,:,:,None,:]-bank
                    good=np.all(np.maximum(abs(d).max(-1),abs(d@rot.T).max(-1))>=.5+half(a)-1e-10,axis=-1)&(abs(pts).max(-1)+half(a)<=L/2+1e-10)
                    counts=good.sum(1);phase=counts.argmax(1) if m else np.repeat(counts.sum(0).argmax(),9)
                    grid=np.concatenate([pts[r,:,t][good[r,:,t]] for r,t in enumerate(phase)])
                    q=np.r_[np.c_[bank,np.zeros(15)],np.c_[grid,np.full(len(grid),a)]]
                    q[:,:2]*=1+2e-8;bb=serialize(q);ck=verify(bb,len(q))
                    if all(z['reason']=='ok' and DD(z['side'])<=DD(str(GATE)) for z in ck.values()):
                        if cert[m] is None or len(q)>cert[m][0]:cert[m]=(len(q),bb,ck,h,ni)
        for source in [0,1]:
            for phase in sorted(set(int(np.argmin([r[3][source,m] for r in raw])) for m in [0,1])):
                ni,vp,ar,sc,ca=raw[phase];records.append((h,source,ni,vp,ar[source].copy(),sc[source].copy(),ca.copy()))
    ids=set()
    for source in [0,1]:
        subset=[i for i,r in enumerate(records) if r[1]==source]
        for m in (0,1):
            ids.update(sorted(subset,key=lambda i:records[i][5][m])[:130])
        ids.update(rg.choice(subset,40,replace=False).tolist())
    seeds=[[],[]];roles=[[],[]];spec=[]
    for idx in sorted(ids):
        h,srcmask,ni,vp,ar,sc,ca=records[idx];bank=bankreg[h]
        # Exactly matching labels. Assignment is performed once at locked
        # phases, and is shared between arms.
        target=np.r_[np.c_[bank,np.zeros(15)],np.c_[ar[0,:,:2],np.full(14,a)]]
        I,J=linear_sum_assignment(cdist(orig[:,:2],target[:,:2]))
        for m in [0,1]:
            q=target.copy();q[15:,:2]=ar[m,:,:2];q=q[J]
            role=np.r_[np.full(15,-1),ar[m,:,2].astype(int)][J]
            seeds[m].append(q);roles[m].append(role)
        spec.append([h,srcmask,ni,float(sc[0]),float(sc[1]),int(ca[0]),int(ca[1])])
    poses=np.asarray(seeds);row=np.array(roles);assert (row[0]==row[1]).all()
    np.savez(out/'seeds.npz',p=poses,row=row)
    (out/'specs.json.gz').write_bytes(gzip.compress(json.dumps(spec).encode(),mtime=0))
    c=np.array(cap);rec=dict(donor_sha=hashlib.sha256(b).hexdigest(),angle_degrees=-21,bank_count=len(bankreg),normal_phases=8,tangential_phases=20,paired_integer_masks=len(ids),seed_sha=hashlib.sha256(poses.astype('<f8').tobytes()+row.astype('<i8').tobytes()).hexdigest(),
        max_prefit_cardinality_with_15_axis=[int(y) for y in 15+c.max(0)],prefit_cases_with_capacity_advantage=int((c[:,1]>c[:,0]).sum()),stage_caps=[220,360,360],stages_L=[5.959,5.928,5.940447],
        fixed_stop='One n29 transfer, no further result-conditioned starts. 660 banks * 8 normal offsets; fixed -21 degrees no angle sweep. Both arms share masks chosen by both policies, 20 shifts. Endpoints are refitted and metric-verified before counting. No other count if gate fails.')
    axis_ok=np.array(axis_ok,bool); cc=c[axis_ok]
    rec.update(compatible_bank_normal_cases=int(axis_ok.sum()),compatible_bank_cases_phase_advantage=int((cc[:,1]>cc[:,0]).sum()),compatible_bank_max_counts=(15+cc.max(0)).tolist())
    rc=[]
    for m,(n,bb,ck,h,ni) in enumerate(cert):
        (out/f'prefit_{m}.csv').write_bytes(bb);rc.append(dict(count=n,sha256=hashlib.sha256(bb).hexdigest(),v20=ck,bank=h,normal=ni))
    (out/'prefit.json').write_text(json.dumps(rc,indent=2))
    (out/'registration.json').write_text(json.dumps(rec,indent=2));print(rec,flush=True)
def go(out,m):
    r=json.loads((out/'registration.json').read_text());z=np.load(out/'seeds.npz');a=np.deg2rad(r['angle_degrees']);u=np.array([np.cos(a),np.sin(a)]);v=np.array([-u[1],u[0]])
    rr=[];best=None
    for it,(q,row) in enumerate(zip(z['p'][m],z['row'][m])):
        q=q.copy();mask=row>=0;uniq,ix=np.unique(row[mask],return_inverse=True)
        if not m:ix*=0
        K=int(ix.max()+1);t0=q[mask,:2].copy();st=[];bestq=None
        for stage,(L,num) in enumerate(zip(r['stages_L'],r['stage_caps'])):
            if stage==0:
                x=np.r_[q[~mask,:2].ravel(),np.zeros(1+K)]
                def obj(x):
                    q[~mask,:2]=x[:30].reshape(-1,2);q[mask,:2]=t0+x[30]*v+x[31:][ix,None]*u
                    f,g,s=ev(q,L,1);de=np.bincount(ix,weights=g[mask,:2]@u,minlength=K)
                    return f,np.r_[g[~mask,:2].ravel(),(g[mask,:2]@v).sum(),de]
            else:
                x=q.ravel().copy()
                def obj(x):
                    q[:]=x.reshape(-1,3);f,g,s=ev(q,L,int(stage==1));return f,g.ravel().copy()
            res=minimize(obj,x,method='L-BFGS-B',jac=True,options=dict(maxiter=num,maxfun=num,ftol=1e-16,gtol=1e-9,maxls=22));obj(res.x)
            t=align(q);t[:,:2]+=1e-6;fit=refit(t,6.6,.6,clearance=8e-8);st.append([res.nfev,None if fit is None else float(fit[0])])
            if fit is not None and (bestq is None or fit[0]<bestq[0]):bestq=fit
        rec=dict(it=it,stages=st,side=None if bestq is None else bestq[0])
        if bestq is not None and (best is None or bestq[0]<float(best[0])+4e-7 or bestq[0]<GATE):
            bb=serialize(bestq[1]);ck=verify(bb,29)
            if all(x['reason']=='ok' for x in ck.values()):
                side=max(DD(x['side']) for x in ck.values());rec.update(measured=str(side),v20=ck)
                if best is None or side<best[0]:best=(side,it,ck,hashlib.sha256(bb).hexdigest());(out/f'best_{m}.csv').write_bytes(bb)
        rr.append(rec)
        if it%45==0:print(m,it,None if best is None else float(best[0]),flush=True)
    (out/f'rows_{m}.json.gz').write_bytes(gzip.compress(json.dumps(rr).encode(),mtime=0));(out/f'arm_{m}.json').write_text(json.dumps(dict(best=[str(best[0]),*best[1:]],passed=best[0]<=DD(str(GATE)),evals=sum(s[0] for r in rr for s in r['stages']),starts=len(rr)),indent=2))
if __name__=='__main__':
    src,out=map(Path,sys.argv[1:3])
    if sys.argv[3]=='prepare':prepare(src,out)
    else:go(out,int(sys.argv[3]))
