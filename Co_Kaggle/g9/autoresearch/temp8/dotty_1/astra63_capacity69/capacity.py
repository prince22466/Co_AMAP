from pathlib import Path
from fractions import Fraction as F
import csv,sys,hashlib,json,functools
K=10**24
def scalar(t):
    if isinstance(t,int): return t*K
    n=F(str(t))*K
    assert n.denominator==1
    return n.numerator
class I:
    __slots__=('l','h')
    def __init__(self,l,h=None):
        self.l=l; self.h=h if h is not None else l
        assert self.l<=self.h
    def __neg__(self):return I(-self.h,-self.l)
    def __add__(self,a):
        a=pt(a);return I(self.l+a.l,self.h+a.h)
    __radd__=__add__
    def __sub__(self,a):return self+-pt(a)
    def __rsub__(self,a):return pt(a)+-self
    def __mul__(self,a):
        a=pt(a);v=(self.l*a.l,self.l*a.h,self.h*a.l,self.h*a.h)
        return I(min(v)//K,-(-max(v)//K))
    __rmul__=__mul__
    def __truediv__(self,a):
        a=pt(a);assert a.l>0
        return self*I(K*K//a.h,-(-K*K//a.l))
    def __rtruediv__(self,a):return pt(a)/self
    def __abs__(self):
        if self.l>=0:return self
        if self.h<=0:return -self
        return I(0,max(-self.l,self.h))
    def __repr__(self):return f'[{self.l/K:.12f}, {self.h/K:.12f}]'
def pt(a):return a if isinstance(a,I)else I(scalar(a))
def big(a,b):return pt(a).l>pt(b).h
def sm(a,b):return pt(a).h<pt(b).l
@functools.lru_cache(None)
def trig(x):
    # cos through degree 24 and sin through 25 on [-1,1].
    # Each first omitted term < 1 / 26! < 1/K.
    assert -K<=x<=K
    if x==0:return pt(1),pt(0)
    a=I(x); z=a*a; C=S=pt(1)
    for k in range(12,0,-1):
        C=1-z*C/((2*k)*(2*k-1)); S=1-z*S/((2*k)*(2*k+1))
    err=I(-1,1)
    return C+err,a*S+err
def cs(a):
    a=pt(a);m=abs(a)
    if m.h>K:
        assert m.h<scalar('1.5')
        c,s=cs(a/2);return c*c-s*s,2*s*c
    return I(trig(m.h)[0].l,trig(m.l)[0].h),I(trig(a.l)[1].l,trig(a.h)[1].h)
def H(a):c,s=cs(a);return (c+abs(s))/2
def rat(t):
    f=F(t)*K;return I(f.numerator//f.denominator,-(-f.numerator//f.denominator))


# Certify a bracket for pi/2: alternating atan via Machin's identity.
def atan(q):
    z=sum((F((-1)**k,q**(2*k+1)*(2*k+1)) for k in range(24)),F(0))
    return rat(z)+I(0,rat(F(1,49*q**49)).h)
pi2=8*atan(5)-2*atan(239)
assert sm(abs(pi2-pt("1.570796326794896619231322")),".000000000000000000000015")

def inside(x,m,M):return big(x,m)and sm(x,M)
import numpy as np
root=Path(__file__).resolve().parent.parent/'astra63_synthesis69' if '__file__' in globals() and not __file__.startswith('<') else Path('dotty_1/astra63_synthesis69')
pin={'straight':'0aef0e3f984d9520c58e1ad5fff102a3ac2590ef9b9483e07d89844c8ee7f2f5','stagger':'e56a8f43c790a3fbbc05710f69a7b0a8b42567d6a54129caa2a2117dd40740b6'}
def get(mode):
    f=root/mode/'assembly_64_8.82219.csv'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==pin[mode]
    with f.open()as fh:rows=list(csv.DictReader(fh))
    assert len(rows)==64 and all(int(t['square_id'])==i and t['n']=='64'for i,t in enumerate(rows))
    return [(rat(t['x']),rat(t['y']),rat(t['angle']))for t in rows]
# integer projection scale of 10^6 per coordinate, 10^12 per dot product
M=10**6
def rnd(z):
    x=((z.l+z.h)*M+K)//(2*K)
    assert max(abs(z.l*M-K*x),abs(z.h*M-K*x)) < K # error < 1 / M
    return x
def floor(z):return z.l*M//K
def normal(t):
    if sm(t,-1):c,s=cs(t+pi2);c,s=s,-c
    elif big(t,1):c,s=cs(t-pi2);c,s=-s,c
    else:c,s=cs(t)
    return rnd(c),rnd(s)
def rad(t1,t2):
    z=abs(t1-t2)
    if big(z,'.9'):z=z-pi2
    return H(z)
def dotUpper(x,y,c,s,drift):
    return abs(c*x+s*y)+(abs(c)+abs(s))*drift+22*M
def mat(z):return (z.l*10**12)//K
def pts():
    # [.5, W-.5] with W<=8.82220; round the last box outwards.
    n=(7822200+step-1)//step
    z=500000+step//2+step*np.arange(n,dtype=np.int64)
    assert int(z[-1])+step//2>=8322200 and int(z[-1])<8500000
    return np.repeat(z,n),np.tile(z,n)
def rows(P,held):
    out=[]
    for i in held:
        x,y,a=P[i];c,s=normal(a)
        assert inside(x,0,9)and inside(y,0,9)
        out.append((rnd(x),rnd(y),a,c,s))
    return out
def disk(P,held):
    x,y=pts()
    for px,py,a,c,s in rows(P,held):
        u=x-px;v=y-py
        d0=(dotUpper(u,v,c,s,r+step//2)//M+1)
        d1=(dotUpper(u,v,-s,c,r+step//2)//M+1)
        m=np.maximum(d0-floor(la/2),0)**2+np.maximum(d1-floor(la/2),0)**2>=250000000000
        x=x[m];y=y[m]
    return x,y

def sat(P,held,xy):
    x,y=xy
    retained=np.zeros(len(x),dtype=bool)
    stats=[]
    obstacles=rows(P,held)
    for k in range(-9,9):
        # 18 sectors centered at multiples of 5 degrees, including -45.
        # Every free bearing modulo a right angle is covered.
        t=pi2*k/18;c,s=normal(t)
        mn=mat(mu*H(t))
        mask=(np.minimum.reduce([x,y,8822200-x,8822200-y])+step//2)*M>=mn
        # Cells already kept do not need to be reconsidered.
        mask &= ~retained
        arr=np.flatnonzero(mask)
        for px,py,a,c0,s0 in obstacles:
            if not len(arr):break
            u=x[arr]-px;v=y[arr]-py
            close=(abs(u)<1600000)&(abs(v)<1600000)
            if not close.any(): continue
            idx=np.flatnonzero(close); u=u[idx]; v=v[idx]
            h=rad(a,t)
            ma=mat(la/2+mu*h);mbb=mat(mu/2+la*h);shift=r+step//2
            rem=((dotUpper(u,v,c0,s0,shift)<ma)&(dotUpper(u,v,-s0,c0,shift)<ma)&
                 (dotUpper(u,v,c,s,shift)<mbb)&(dotUpper(u,v,-s,c,shift)<mbb))
            keep=np.ones(len(arr),dtype=bool);keep[idx[rem]]=False
            arr=arr[keep]
        stats.append(len(arr));retained[arr]=True
    assert sum(stats)==int(retained.sum())
    return (x[retained],y[retained]),stats
def qdirs():
    return [normal(pi2*k/6)for k in range(-6,6)]
def cover(X,d):
    # d selects sort direction only; every clique is rechecked exactly.
    x,y=X;c,s=normal(pi2*d/90)
    order=np.argsort(x*c+y*s,kind="stable")
    a=np.asarray(qdirs(),dtype=np.int64)
    P=x[order,None]*a[:,0]+y[order,None]*a[:,1]
    limit=mat(cs(pi2/12)[0])-np.sum(np.abs(a),axis=1)*step-22*M
    assert (limit>0).all()
    cells=[]
    while len(order):
        k=(abs(P-P[0])<limit).all(axis=1)
        z=P[k];ind=np.flatnonzero(k)
        for _ in range(24):
            lo=z.min(axis=0);hi=z.max(axis=0)
            i=int((hi-lo-limit).argmax())
            if hi[i]-lo[i]<limit[i]:break
            if 2*z[0,i]<lo[i]+hi[i]:ok=z[:,i]<lo[i]+limit[i]
            else:ok=z[:,i]>hi[i]-limit[i]
            z=z[ok];ind=ind[ok]
        assert len(z)>0
        margin=int((limit-np.ptp(z,axis=0)).min());assert margin>0
        ids=order[ind]
        cells.append(dict(n=len(ids),margin_1e12=margin,indices_sha=hashlib.sha256(np.asarray(ids,dtype='<u4').tobytes()).hexdigest()))
        k[:]=True;k[ind]=False;order=order[k];P=P[k]
    assert sum(c['n']for c in cells)==len(x)
    return cells
step=12500;r=5000
la=pt('.995');mu=pt('.959')
assert sm(la*2*H(pt('.005')),1)
assert sm(mu*2*H(pi2/36),1)
a6={'straight':[47,51,54,58,62,63],'stagger':[45,48,54,57,60,63]}
a5={'straight':[47,51,54,58,61],'stagger':[45,48,54,57,63]}

def part(X,mask,d):
    cells=cover((X[0][mask],X[1][mask]),d)
    return dict(sort_degrees=d,area_cells=int(mask.sum()),cap=len(cells),cliques=cells)
def audit(mode,number,keepcaps):
    P=get(mode)
    ids=(a5 if number==5 else a6)[mode]
    held=list(range(44 if keepcaps else 42))+ids
    Q=disk(P,held);X,stats=sat(P,held,Q);x,y=X
    # Owner is x+y <= 8.8222 or > 8.8222, regardless of inventory or chosen width.
    # Boxes touching the cut are charged independently to both sides (a relaxation).
    left=(x+y<=8822200+step)
    right=(x+y>=8822200-step)
    assert (left|right).all()
    # Deterministic sorting controls speed only. All certificates checked by projection.
    d1=0 if mode=='straight' else 30
    d2=60
    L=part(X,left,d1);R=part(X,right,d2)
    A=part(X,x+y<=3000000+step,0)
    B=part(X,x+y>=14644400-step,90)
    z=Q[0]+Q[1]
    diskleft=part(Q,z<=8822200+step,d1)
    diskright=part(Q,z>=8822200-step,d2)
    disk_only=len(held)+diskleft['cap']+diskright['cap']
    w=len(held)+L['cap']+R['cap']
    if keepcaps or number==6:
        assert w<69
    return dict(guarded=held,guards=len(held),mode=mode,retained_caps=keepcaps,
                tilt_registers=ids,initial_cells=len(pts()[0]),disk_survive=len(Q[0]),
                disk_only_upper=disk_only,sat_survive=len(x),new_per_angle_sector=stats,lower_half=L,upper_half=R,
                low_tip=A,high_tip=B,crossing_cells=int((left&right).sum()),
                free_capacity=L['cap']+R['cap'],overall_cap=w,excludes_69=(w<69))
def main():
    report=dict(pins=pin,width_ceil="8.82220",guard_xy="0.005",guard_rad="0.005",
                step="0.0125",held_core=".995",free_core=".959",cases=[])
    for mode in pin:
        for keepcaps in (True,False):
            for number in [5,6]:
                row=audit(mode,number,keepcaps)
                print(mode,number,'held-caps' if keepcaps else 'free-caps',
                      'bound',row['guards'],'+',row['lower_half']['cap'],'+',row['upper_half']['cap'],
                      '=',row['overall_cap'],'disk-only',row['disk_only_upper'],'tips',row['low_tip']['cap'],row['high_tip']['cap'])
                report['cases'].append(row)
    txt=json.dumps(report,indent=2,sort_keys=True)+'\n'
    print('sha256',hashlib.sha256(txt.encode()).hexdigest())
    if len(sys.argv)>1:
        out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
        (out/'proof.json').write_text(txt)
if __name__=='__main__':main()

