"""One pre-specified paired torus-cut experiment; no external layout input."""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import hashlib, json, time, sys, ctypes as C, subprocess, resource
from decimal import Decimal
from transfer_patch import serialize, verify

N=72
L=8.980
G=1+3e-8
REG='bae430860954e31d696763edc1b53dc8bcf0f99d'
Q={9:[1,2,3,4],8:list(range(1,7)),7:[1,2,3,4],6:[1,2],5:[0,1],4:[1,2]}
I,J=np.triu_indices(72,k=1)
A0=.5*np.arcsin(2/9)
sha=lambda b:hashlib.sha256(b).hexdigest()
here=Path(__file__).resolve().parent

def cpu():
    u=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+u.ru_utime+u.ru_stime

def seam(q,k):
    return [i for i in range(1,9) if (i+k)%q==0]

def choose(q,seed,old,maximize):
    def rank(k):
        count=len(set(seam(q,k))^set(old))
        return (-count if maximize else count,(k-seed)%q,k)
    return min(Q[q],key=rank)

def guide(q,k):
    a=.5*np.arcsin(2/q)
    c=np.cos(a);s=np.sin(a)
    x=np.arange(N)//8;y=np.arange(N)%8
    return np.c_[(x-4)*c,((x+k)%q-(q-1)/2)*s+(y-3.5)/c,np.full(N,a)]

def axes(p):
    t=A0+(p[:,2]-A0+np.pi/4)%(np.pi/2)-np.pi/4
    return np.c_[np.cos(t),np.sin(t)]

def margin(p,i,j):
    e=axes(p)
    d=p[j,:2]-p[i,:2]
    h=.5*(1+abs(np.cos(p[j,2]-p[i,2]))+abs(np.sin(p[j,2]-p[i,2])))
    lon=np.stack([(e[ix]*d).sum(axis=1)-h for ix in (i,j)])
    other=np.stack([abs(e[ix,0]*d[:,1]-e[ix,1]*d[:,0])-h for ix in (i,j)])
    return lon.max(axis=0),other.max(axis=0),np.maximum.reduce([other.max(axis=0),lon.max(axis=0),-lon.min(axis=0)-2*h])

def rails(p,seed):
    info=[]
    for r in range(7):
        line=8*np.arange(9)+r+(np.arange(9)+seed)//9
        lon,other,_=margin(p,line[:-1],line[1:])
        moved=(lon<=-.01)&(other>=-.001)
        info.append(dict(r=r,idx=line.tolist(),switched_at=(1+np.flatnonzero(moved)).tolist(),
                         longitudinal=lon.tolist(),transverse=other.tolist()))
    return info

def physical(p):
    assert p.shape==(72,3) and np.isfinite(p).all()
    _,_,gap=margin(p,I,J)
    rad=.5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))
    lo=p[:,:2]-rad[:,None];hi=p[:,:2]+rad[:,None]
    walls=np.c_[hi,-lo]-L/2
    v=np.maximum(0,np.r_[-gap,walls.ravel()])
    def describe(k):
        if k<len(I):return dict(ids=[int(I[k]),int(J[k])],error=float(v[k]))
        n,sign=divmod(int(k)-len(I),4)
        return dict(ids=[n],wall=['+x','+y','-x','-y'][sign],error=float(v[k]))
    return dict(min_gap=float(gap.min()),box=(hi.max(axis=0)-lo.min(axis=0)).tolist(),
                worst=[describe(k) for k in np.argsort(-v,kind='stable')[:2]],
                conflicts=int((gap< -1e-8).sum()),outside=int((walls>1e-8).sum()),sq=float(v@v))

def parse(out,name,p):
    z=p.copy();z[:,:2]*=G
    raw=serialize(z)
    v=verify(raw,72)
    success=all(t['reason']=='ok' for t in v.values())
    (out/(name+'.csv')).write_bytes(raw)
    return dict(file=name+'.csv',sha256=sha(raw),v20=v,accepted=success,
                reaches=success and all(Decimal(t['side'])<=Decimal('8.980') for t in v.values()))

def check(out,name,p):
    z=physical(p)
    if z['min_gap']>=-1e-10:z['verified']=parse(out,name,p)
    return z

def load_kernel(out):
    kernel=here.parents[1]/'research_astra_solver/corner456/bevel.cpp'
    text=kernel.read_text()
    # This pilot weights each wall equally with each pair. The old kernel
    # doubled wall costs; change its wall term and both wall gradients only.
    old='F+=2*e*e';new='F+=e*e'
    assert text.count(old)==1 and text.count('+=4*e*')==2
    modified=text.replace(old,new).replace('+=4*e*','+=2*e*')
    subprocess.run(['g++','-O3','-fPIC','-shared','-x','c++','-','-o',str(out/'kernel.so')],
                   input=modified.encode(),check=True)
    lib=C.CDLL(str((out/'kernel.so').resolve()))
    D=C.c_double;I0=C.c_int;A=C.c_void_p
    lib.loss.argtypes=[I0,A,D,I0,D,A,A];lib.loss.restype=D
    return lib,dict(original=sha(text.encode()),unit_wall=sha(modified.encode()))

def press(p,h,lib,limit,anchor):
    weight=np.array([.002,.002,.02]) if anchor else np.zeros(3)
    a=h[0,2]
    bounds=[(-L/2,L/2),(-L/2,L/2),(a-np.pi/4,a+np.pi/4)]*N
    best=[np.inf,None,0]
    class Stop(Exception):pass
    def fun(x):
        if best[2]>=limit:raise Stop
        z=np.ascontiguousarray(x.reshape(-1,3))
        g=np.zeros_like(z);stats=np.zeros(2)
        v=lib.loss(len(z),z.ctypes.data,L,0,0.,g.ctypes.data,stats.ctypes.data)
        best[2]+=1
        e=z-h
        v+=np.sum(weight*e*e);g+=2*weight*e
        if v<best[0]:best[:2]=[v,z.copy()]
        return v,g.ravel()
    try:
        minimize(fun,p.ravel(),jac=True,method='L-BFGS-B',bounds=bounds,
             options=dict(maxiter=limit,maxfun=limit,maxls=24,gtol=1e-11,ftol=1e-17,maxcor=18))
    except Stop:pass
    assert abs(best[0]-physical(best[1])['sq']-np.sum(weight*(best[1]-h)**2))<1e-10
    return best[1],best[2]

def stage(out,lib,seed,q,k,mode,last,ref,store):
    tag=f's{seed}_{mode}_q{q}'
    p=ref.copy()
    if last:
        p+=.75*(last[0]-last[1])
    ang=ref[0,2]
    lo=np.array([-4.49,-4.49,ang-np.pi/4]);hi=np.array([4.49,4.49,ang+np.pi/4])
    p=np.clip(p,lo,hi)
    u,n1=press(p,ref,lib,120,True)
    w,n2=press(u,ref,lib,240,False)
    hist=dict(tag=tag,k=k,q=q,seams=seam(q,k),eval=[n1,n2],seed=seed,mode=mode)
    for label,z in [('init',p),('anchored',u),('released',w)]:
        assert np.all(z>=lo) and np.all(z<=hi)
        store[tag+'_'+label]=z
        hist[label]=check(out,tag+'_'+label,z)
    paths=rails(w,seed)
    x,y=[t['error'] for t in hist['released']['worst']]
    hist.update(rails=paths,switched=sum(bool(t['switched_at']) for t in paths))
    hist['gate']=q==4 and x<=.001 and y<=.00075 and hist['switched']==7
    return hist,w

def finish(out,name,q):
    from screen import ctr
    from solver import Sym,fixed
    from slp import local
    from transfer import length
    s=Sym(q,np.arange(len(q)),False)
    w=fixed(ctr(q),s,.4)
    if w is None:return dict(status='fixed LP missed')
    path=[float(length(w))]
    for a in [.016]*3+[.008]*3+[.004]*3+[.001]*3:
        t=local(ctr(w),s,a)
        if t is not None and length(t)<length(w) and physical(t)['min_gap']>=-1e-10:w=t
        path.append(float(length(w)))
    return dict(trail=path,output=check(out,name,w))

def main(out):
    assert not (out/'result.json').exists()
    data=dict(board=REG,guide={},states=[],target=L,dilation=G)
    refs={}
    # Gate: all finite physical reference cuts before any numerical fit.
    for q,ks in Q.items():
        for k in ks:
            p=guide(q,k);refs[q,k]=p
            a=check(out,f'guide_{q}_{k}',p)
            assert a['verified']['accepted'] and a['min_gap']>=-1e-12
            a.update(seams=seam(q,k),q=q,k=k)
            data['guide'][f'{q}_{k}']=a
    data['gate_cpu']=cpu()
    print('All',len(refs),'guides accepted',cpu())
    lib,data['kernel']=load_kernel(out)
    store={};ends={};selected=set()
    for seed in Q[9]:
        h=refs[9,seed];z,w=stage(out,lib,seed,9,seed,'common',None,h,store)
        data['states'].append(z)
        for arm in ['min','max']:
            last=(w,h);prev=seam(9,seed)
            for q in range(8,3,-1):
                k=choose(q,seed,prev,arm=='max');g=refs[q,k]
                z,v=stage(out,lib,seed,q,k,arm,last,g,store)
                z['seam_delta']=len(set(prev)^set(z['seams']))
                data['states'].append(z)
                last=(v,g);prev=seam(q,k)
            ends[seed,arm]=z
            print(seed,arm,z['released']['worst'],z['switched'],cpu())
    np.savez_compressed(out/'states.npz',**store)
    for arm in ['min','max']:
        ok=[(*[z['error'] for z in ends[seed,arm]['released']['worst']],seed)
            for seed in Q[9] if ends[seed,arm]['gate']]
        if ok:selected.add(min(ok)[-1])
    data.update(gate=bool(selected),selected=sorted(selected),calls=sum(sum(z['eval']) for z in data['states']),
                states_sha=sha((out/'states.npz').read_bytes()))
    if selected:
        data['finish']={f'{seed}_{arm}':finish(out,f'final_{seed}_{arm}',store[f's{seed}_{arm}_q4_released'])
                        for seed in sorted(selected) for arm in ['min','max']}
    data['cpu']=cpu()
    (out/'result.json').write_text(json.dumps(data,indent=2)+'\n')
    print('Gate',bool(selected),'calls',data['calls'],'CPU',cpu())

if __name__=='__main__':main(Path(sys.argv[1]))
