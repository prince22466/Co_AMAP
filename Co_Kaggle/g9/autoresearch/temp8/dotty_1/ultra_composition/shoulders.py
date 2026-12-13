"""Trim actual face owners, then export tight anisotropic shoulder widths."""
import argparse,collections,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from ..ultra_318.strike import V20,verts,hv,intra,validate,fold
from ..ultra_58_crop.crop import BASE

PAD=6e-7
EPS=2e-7
PITCH=1.+PAD
AVOID=(242,274)
NMAX=1000

def enlarge(P):
    Q=P.copy();c=P[:,:2].mean(axis=0)
    Q[:,:2]=c+(P[:,:2]-c)*(1.+1.18e-7)
    return Q

def tight(P):
    V=verts(P).reshape(-1,2)
    return V.max(axis=0)-V.min(axis=0)

def trim_states(P,depth=3,maxlost=8):
    V=verts(P)
    low=V.min(axis=1);high=V.max(axis=1)
    n=len(P)
    q=[((),0)];seen={()}
    for drop,d in q:
        keep=np.ones(n,dtype=bool);keep[list(drop)]=False
        R=low[keep];S=high[keep]
        z=R.min(axis=0);w=S.max(axis=0)
        yield drop,d,w-z
        if d==depth:continue
        for axis in (0,1):
            for sign in (-1,1):
                owner=np.flatnonzero(keep&((low[:,axis]<=z[axis]+EPS) if sign<0 else (high[:,axis]>=w[axis]-EPS)))
                J=tuple(sorted(drop+tuple(map(int,owner))))
                if len(J)<=maxlost and len(J)<n and J not in seen:
                    seen.add(J);q.append((J,d+1))

def sources():
    b=Path('submission_13.csv')
    assert hashlib.sha256(b.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    D={n:np.array(p,float) for n,p in groups(b)}
    ref=np.array([max(1.,np.ceil(np.sqrt(n))) for n in range(NMAX+1)],float)
    for n,P in D.items():ref[n]=min(ref[n],float(tight(P).max()))
    return D,ref

def arithmetic(ref,D,depth,maxlost):
    ordinary=np.full(len(ref),np.inf)
    untrim_records={}
    best_trim=np.full(len(ref),np.inf)
    trim_records={}
    potential={1:{},2:{}};potential_whole={1:{},2:{}};skipped=collections.Counter()
    total=0;counts=collections.Counter()
    for n,P0 in sorted(D.items()):
        P=enlarge(P0)
        f=fold(P[:,2]);s0=np.cos(f)+np.sin(f);credit=(s0-1)/(s0+1);credit_total=float(credit.sum())
        for drop,d,h0 in trim_states(P,depth=depth,maxlost=maxlost):
            counts[d]+=1
            q=n-len(drop)
            xcredit=credit_total-float(credit[list(drop)].sum())
            w,h=h0+3*PAD
            w0=max(w,h)
            # L must reach one sawtooth side threshold. Pure integer floor
            # thresholds would not beat the corresponding grid in score.
            x=w+PITCH*np.arange(32)
            y=h+PITCH*np.arange(32)
            A=np.unique(np.r_[x[(x>=w0-1e-12)&(x<=32.)],y[(y>=w0-1e-12)&(y<=32.)]])
            u=np.floor((A-2*PAD)/PITCH+2e-10).astype(int)
            r=np.maximum(0,np.floor((A-w)/PITCH+2e-10).astype(int))
            t=np.maximum(0,np.floor((A-h)/PITCH+2e-10).astype(int))
            top=np.minimum(NMAX,q+u*(r+t)-r*t)
            prev=q-1
            for L,s,rx,ty,m in zip(A,u,r,t,top):
                total+=1
                if m<q:continue
                if m<=prev:continue
                o=dict(donor=n,drop=list(drop),d=d,core=q,raw=list(map(float,h0)),
                       width=float(L),row=int(s),right=int(rx),top=int(ty),capacity=int(m))
                arr=best_trim if d else ordinary
                tab=trim_records if d else untrim_records
                for nn in np.flatnonzero(ref[prev+1:m+1]>L+1e-7)+prev+1:
                    if nn in AVOID:continue
                    if L<arr[nn]-2e-9:
                        arr[nn]=L;tab[int(nn)]=o|dict(destination=int(nn))
                prev=int(m)
                if rx+ty==0:continue
                for k,options in (potential if d else potential_whole).items():
                    dest=int(m+k)
                    if dest>NMAX or dest in AVOID:continue
                    if dest>L*L+2e-6:
                        skipped['area']+=1;continue
                    if dest>int(np.floor(L))*L+xcredit+3e-6:
                        skipped['strike']+=1;continue
                    if xcredit<1e-10 and dest>int(np.floor(L))**2:
                        skipped['upright']+=1;continue
                    prev0=options.get(dest,{}).get('width',np.inf)
                    if L<min(ref[dest]-2e-7,prev0-2e-9):
                        options[dest]=o|dict(destination=dest,extra=k,
                                             optimistic_gain=float((ref[dest]-L)/np.sqrt(dest)))
    return dict(models=int(total),states=dict(counts),uncropped=list(untrim_records.values()),
                trimmed=list(trim_records.values()),potential={k:list(d.values()) for k,d in potential.items()},
                potential_whole={k:list(d.values()) for k,d in potential_whole.items()},screen_exclusions=dict(skipped))

def make(o,D):
    a=o['donor'];drop=o['drop'];L=o['width'];u=o['row'];r=o['right'];t=o['top']
    X=np.delete(enlarge(D[a]),drop,axis=0)
    V=verts(X).reshape(-1,2);X[:,:2]+=PAD-V.min(axis=0)
    def grid(vals):
        out=np.array(vals,float)
        return np.c_[out,np.zeros(len(out))] if len(out) else np.empty((0,3))
    R=grid([(L-r*PITCH+k*PITCH+.5,PAD+j*PITCH+.5) for k in range(r) for j in range(u)])
    T=grid([(PAD+j*PITCH+.5,L-t*PITCH+k*PITCH+.5) for k in range(t) for j in range(u-r)])
    B=np.r_[R,T]
    W=np.r_[X,B]
    assert len(W)==o['capacity']
    assert np.min(verts(W))>=0 and np.max(verts(W))<=L+1.e-10 and intra(W)>2.e-8
    return X,B

def strongest(A,ref):
    per={}
    for q in A:
        k=q['destination']
        if k not in per or q['width']<per[k]['width']:per[k]=q
    total=math.fsum((ref[n]-q['width'])/np.sqrt(n) for n,q in per.items())
    return per,float(total)

def validate_A(o,D,ref,out):
    X,B=make(o,D);n=o['destination']
    P=np.r_[X,B][:n]
    v=validate(out,P,len(P),o['width'])
    v.update(source=o,destination=n,old=float(ref[n]),gain=float((ref[n]-v['side'])/np.sqrt(n)))
    return v

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);a.add_argument('--depth',type=int,default=3)
    a.add_argument('--maxlost',type=int,default=8);a.add_argument('--sample',type=int,default=18)
    args=a.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    D,ref=sources()
    A=arithmetic(ref,D,args.depth,args.maxlost)
    U,g=strongest(A['uncropped'],ref)
    Q,k=strongest(A['trimmed'],ref)
    Z,z=strongest(A['uncropped']+A['trimmed'],ref)
    newer=[q for n,q in Q.items() if n not in U or q['width']<U[n]['width']-2e-8]
    newer.sort(key=lambda t:-(ref[t['destination']]-t['width'])/np.sqrt(t['destination']))
    A.update(baseline=BASE,official=V20,depth=args.depth,maxlost=args.maxlost,
             donors=len(D),ordinary_projected_gain=g,
             trim_standalone_projected_gain=k,
             union_projected_gain=z,incremental=z-g,trim_incremental=newer,verified=[])
    (out/'report.json').write_text(json.dumps(A,separators=(',',':'))+'\n')
    print('arith',A['states'],len(U),len(Q),g,k,z,len(newer),flush=True)
    for j,q in enumerate(newer[:args.sample]):
        r=out/f'trim_{j}_{q["destination"]}';r.mkdir(exist_ok=True)
        a=validate_A(q,D,ref,r);a['path']=f'{r.name}/{a["file"]}';A['verified'].append(a)
        print('trim',q['destination'],q['donor'],q['drop'],a['gain'],flush=True)
    (out/'report.json').write_text(json.dumps(A,separators=(',',':'))+'\n')

if __name__=='__main__':main()
