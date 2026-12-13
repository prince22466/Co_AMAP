"""One bounded calibration: price newly activated planes at hard orientations."""
import csv, io, sys, json, hashlib, warnings, time, itertools
from decimal import Decimal as D
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from transfer_patch import verify, serialize

src_hash = [
'f05200bc06b49c849bbba3831e19428d1b902fc221ef4d50ba1ce08d9243804b',
'5cdb473ef45c6dfb06b6e11e4250e8c7cc35d7b99776cc873581c37213016078',
'04a7c81b41565b3f5c2e8eb20cd620795461d04e5e593fc4dc3e43cdb6dda540']
N=17; W=N*2; Z=W+1; F=Z+8*N; PAD=1.5e-7
A=np.arange(32)*np.pi/16
U=np.c_[np.cos(A),np.sin(A)]
H=(abs(np.cos(A[:,None]-A[None,:8]))+abs(np.sin(A[:,None]-A[None,:8])))/2
P=list(itertools.combinations(range(N),2))
I,J=np.array(P).T
counts=dict(initial=0,pricing=0,check=0,milp=0)
sha=lambda b:hashlib.sha256(b).hexdigest()
clk=time.process_time

def save(o,k,d):
    (o/k).write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')

def gaps(c,y):
    return (c[I]-c[J])@U.T-H[:,y[I]].T-H[:,y[J]].T

def exact(o,name,bb):
    (o/name).write_bytes(bb);v=verify(bb,N)
    ok=all(u['reason']=='ok' for u in v.values())
    return dict(file=name,sha=sha(bb),routes=v,legal=ok,
                worst=str(max(D(u['side']) for u in v.values())) if ok else None)

def read(src,o,k):
    b=(src/f'n17_grow_{k}.csv').read_bytes()
    assert sha(b)==src_hash[k]
    (o/f'original{k}.csv').write_bytes(b)
    rows=list(csv.reader(io.StringIO(b.decode())))
    assert rows[0]==['x','y','angle'] and len(rows)==N+1
    bb=('id,n,square_id,x,y,angle\n'+''.join(f'{136+i},17,{i},'+','.join(line)+'\n'
      for i,line in enumerate(rows[1:]))).encode()
    original=exact(o,f'input{k}.csv',bb)
    q=np.array(rows[1:],float);a=q[:,2]*16/np.pi
    y=np.rint(a).astype(int)%8
    assert np.isfinite(q).all() and max(abs(a-np.rint(a))*np.pi/16)<1e-12
    G=gaps(q[:,:2],y);z=np.argmax(G,axis=1)
    assert min(G.max(axis=1))>=-1e-12 and original['legal']
    original.update(raw_hash=sha(b),seed=742+k,y=y.tolist(),z=z.tolist())
    return original

def center(y,z,role):
    counts[role]+=1
    # lower bound on each center coordinate supplies lower-wall rows.
    a=np.zeros((W+len(P),Z)); b=np.zeros(W+len(P))
    h=H[0,y].repeat(2)+PAD
    a[:W,:W]=np.eye(W);a[:W,W]=-1;b[:W]=-h
    rows=W+np.arange(len(P))
    for j in (0,1):
        a[rows,2*I+j]=-U[z,j];a[rows,2*J+j]=U[z,j]
    b[W:]=-H[z,y[I]]-H[z,y[J]]-PAD
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return linprog(np.r_[np.zeros(W),1.],a,b,bounds=[(t,None) for t in h]+[(0,None)],
            method='highs',options=dict(threads=1,time_limit=.2,primal_feasibility_tolerance=1e-9,
                         dual_feasibility_tolerance=1e-9))

def hard(o,name,y,z,role):
    st=clk();r=center(y,z,role)
    meta=dict(status=r.message,cpu_lp=clk()-st,y=y.tolist(),z=z.tolist(),lp_side=r.fun)
    if not r.success:return meta,None
    c=r.x[:W].reshape(N,2);dual=-r.ineqlin.marginals[W:]
    bb=serialize(np.c_[c,A[y]])
    meta.update(exact(o,name+'.csv',bb),dual=dual.tolist())
    if not meta['legal']:return meta,None
    return meta,dict(c=c,y=y,z=z,dual=dual,g=gaps(c,y),width=D(meta['worst']),name=name)

def integer(o,name,menus):
    st=clk();counts['milp']+=1
    dis={};n=F
    for p,opts in enumerate(menus):
        if len(opts)>1:
            dis[p]=slice(n,n+len(opts));n+=len(opts)
    a=[];b=[];eq=[]
    def bearing(i):return slice(Z+8*i,Z+8*i+8)
    for i in range(N):
        t=np.zeros(n);t[bearing(i)]=1;eq.append(t)
        for k in (0,1):
            t=np.zeros(n);t[2*i+k]=-1;t[bearing(i)]=H[0]
            a.append(t);b.append(-PAD)
            t=t.copy();t[2*i+k]=1;t[W]=-1
            a.append(t);b.append(-PAD)
    for p,(i,j) in enumerate(P):
        if p in dis:
            t=np.zeros(n);t[dis[p]]=1;eq.append(t)
        for bidx,m in enumerate(menus[p]):
            u=U[m];t=np.zeros(n)
            t[2*i:2*i+2]=-u;t[2*j:2*j+2]=u
            t[bearing(i)]=t[bearing(j)]=H[m]
            M=0.
            if p in dis:
                M=abs(u).sum()*4+np.sqrt(2)+PAD+1e-7
                t[dis[p].start+bidx]=M
            a.append(t);b.append(M-PAD)
    lo=np.r_[np.full(W,.5),np.sqrt(N),np.zeros(n-Z)]
    hi=np.r_[np.full(W,4.5),5.,np.ones(n-Z)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r=milp(np.eye(1,n,W).ravel(),integrality=np.r_[np.zeros(Z),np.ones(n-Z)],
               bounds=Bounds(lo,hi),constraints=[LinearConstraint(np.array(a),-np.inf,b),
               LinearConstraint(np.array(eq),1.,1.)],options=dict(time_limit=1.,node_limit=512,
               mip_rel_gap=0.,threads=1,random_seed=17,mip_feasibility_tolerance=1e-9))
    finite=lambda x:None if x is None or not np.isfinite(x) else float(x)
    rec=dict(status=r.message,nodes=r.mip_node_count,cpu_mip=clk()-st,side=finite(r.fun),
             lower=finite(r.mip_dual_bound),gap=finite(r.mip_gap),binary=n-Z)
    if r.x is None or np.max(abs(r.x[Z:]-np.rint(r.x[Z:])))>1e-6:return rec,None
    y=r.x[Z:F].reshape(N,8).argmax(axis=1)
    z=np.array([opts[r.x[dis[p]].argmax()] if p in dis else opts[0] for p,opts in enumerate(menus)])
    rec['check'],state=hard(o,name,y,z,'check')
    return rec,state

def propose(s,menus):
    g=s['g'];d=s['dual'];out=[]
    for p in sorted([p for p,u in enumerate(d) if u>1e-7],key=lambda p:(-d[p],p))[:4]:
        eligible=set(range(32))-set(menus[0][p])-set(menus[1][p])
        out.extend((p,m) for m in sorted(eligible,key=lambda m:(-g[p,m],m))[:2])
    return out

def pool(props,first):
    out=[]
    for pair in itertools.zip_longest(props[first],props[1-first]):
        for a in pair:
            if a is not None and a not in out:out.append(a)
    return out[:8]

def price(s,shared,arm):
    st=clk();tr=[]
    for p,m in shared:
        z=s['z'].copy();z[p]=m
        r=center(s['y'],z,'pricing')
        tr.append(dict(p=p,m=m,deficit=-s['g'][p,m],status=int(r.status),
                       price=r.fun if r.success else None))
    order=lambda row: (row['deficit'] if arm else
           (row['price'] if row['price'] is not None else np.inf),row['p'],row['m'])
    selected=[(a['p'],a['m']) for a in sorted(tr,key=order)[:2]]
    return dict(prices=tr,selected=selected,cpu_price=clk()-st)

def summary(s,initial):
    nec=[dict(pair=[i,j],old=initial[p],new=s['z'][p],orig_gap=s['g'][p,initial[p]],
              chosen_gap=s['g'][p,s['z'][p]]) for p,(i,j) in enumerate(P)
              if s['g'][p,initial[p]]<-.0001]
    return dict(name=s['name'],worst=str(s['width']),necessary=nec)

def main(src,o):
    log=dict(board='f6afd8c6',plan_sha=sha(Path(__file__).with_name('PLAN.md').read_bytes()),
             src=[read(src,o,k) for k in range(3)],cases=[],counts=counts)
    save(o,'admission.json',log['src'])
    print('admitted',[r['worst'] for r in log['src']])
    states=[]
    for k,data in enumerate(log['src']):
        y,z=np.array(data['y']),np.array(data['z'])
        rec=dict(seed=k+742,rounds=[],won=False);log['cases'].append(rec)
        rec['direct'],a=hard(o,f'direct{k}',y,z,'initial')
        rec['mip'],b=integer(o,f'base{k}',[[m] for m in z])
        state=None
        if a is not None and b is not None:
            v=min([a,b],key=lambda s:s['width'])
            if v['width']<=D(data['worst']):state=v
        states.append(state)
        rec['baseline']=None if state is None else summary(state,z)
        print(k,'direct',rec['direct'].get('worst'),'mip',rec['mip']['status'],
              rec['mip'].get('check',{}).get('worst'))
    save(o,'baseline.json',log)
    for k,base in enumerate(states):
        if base is None:continue
        z=log['src'][k]['z'];rec=log['cases'][k]
        menus=[[[m] for m in z] for _ in range(2)]
        s=[base,base]
        for j in range(6):
            prop=[propose(t,menus) for t in s];shared=pool(prop,j%2)
            if len(shared)<2:
                rec['early_stop']=dict(round=j,props=prop,pool=shared);break
            rd=dict(props=prop,pool=shared,arms=[price(t,shared,h) for h,t in enumerate(s)])
            rec['rounds'].append(rd)
            for h in (j%2,1-j%2):
                track=rd['arms'][h]
                for p,m in track['selected']: menus[h][p].append(m)
                track['mip'],new=integer(o,f's{k}_r{j}_a{h}',menus[h])
                if new is not None and new['width']<s[h]['width']:s[h]=new
                track['kept']=s[h]['name']
            print(k,j,[str(t['width'])[:14] for t in s],counts,round(clk(),3))
            save(o,'result.json',log)
        rec['final']=[summary(t,z) for t in s]
        delta=min(base['width'],s[1]['width'])-s[0]['width']
        rec.update(delta=str(delta),won=delta>=D('.005'))
    log['wins']=sum(r['won'] for r in log['cases'])
    log['pass_gate']=bool(log['wins']>=2 and any(D(r['final'][0]['worst'])<=D('4.84')
        for r in log['cases'] if 'final' in r) and any(r['won'] and r['final'][0]['necessary'] for r in log['cases']))
    log['cpu']=clk();save(o,'result.json',log)
    print('finished',counts,log['wins'],log['pass_gate'],clk())
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
