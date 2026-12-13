"""S13 n201 -> n197 registered inventory proof."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib

from pathlib import Path
here=Path(__file__).resolve().parent
from ..astra63_recoverbound298.verifier import K,cs,rat,pt,F,H,sm,I,big,pi2
assert __debug__
def locate(k):
    if k.startswith('dotty_1/'): return here.parent/k.removeprefix('dotty_1/')
    if k=='submission_13.csv': return Path('submissions')/k
    return Path(k)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
pins={
    'dotty_1/astra63_recoverbound298/verifier.py':'240edc7168aacb4705d88a492b9ff98f24a61375ad6426e11005fe8b3b9b8fde',
    'autoresearch/common/official_v20.ipynb':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
    'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
    'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
    'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',

}

assert all(sha(locate(k))==v for k,v in pins.items())
from autoresearch.common.score_official import verify
import io,pandas as pd
def audit(q):
    f=io.StringIO();w=csv.writer(f);w.writerow(['x','y','angle']);w.writerows(q);text=f.getvalue()
    r={'decimal':q,'python_float_repr':[tuple(repr(float(a))for a in x)for x in q]}
    for key,prec in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        tab=pd.read_csv(io.StringIO(text),float_precision=prec).to_csv(index=False)
        r[key]=[tuple(a[h]for h in ('x','y','angle'))for a in csv.DictReader(io.StringIO(tab))]
    cert={}
    for key,rows in r.items():
        n,score,loc,why=verify((len(q),rows))
        assert n==len(q)
        cert[key]=dict(side=loc,why=why)
    return cert

def distance(A,B):
    x,y,a=A;u,v,b=B
    c,s=cs(a);e,f=cs(b);X=x-u;Y=y-v
    P=[abs(X*c+Y*s),abs(X*s-Y*c),abs(X*e+Y*f),abs(X*f-Y*e)]
    R=(1+abs(c*e+s*f)+abs(c*f-s*e))/2
    return max(a.l for a in P)-R.h,max(a.h for a in P)-R.l

def physical(rows,w):
    n=len(rows)
    A=[tuple(map(rat,t))for t in rows]
    gap=10*K
    for i,t in enumerate(A):
        for j in range(i):gap=min(gap,distance(t,A[j])[0])
    wall=min((pt(w)/2-H(a)-abs(t)).l for x,y,a in A for t in [x,y])
    assert min(gap,wall)>0,(gap,wall)
    v=audit(rows)
    assert all(r['side'] and r['why']=='ok' and F(r['side'])<F(w) for r in v.values())
    return dict(n=n,pairs=n*(n-1)//2,wall_min=wall,gap_min=gap,v20=v)

import resource



n=201
with open(locate('submission_13.csv')) as f:
    source=[tuple(r[h] for h in ('x','y','angle')) for r in csv.DictReader(f) if r['n']==str(n)]
assert len(source)==n
rows=[tuple(map(rat,t)) for t in source]
p=[r[:2]for r in rows]

def center(k):
    a=[q[k]-H(q[2]) for q in rows]; b=[q[k]+H(q[2]) for q in rows]
    return (I(min(t.l for t in a),min(t.h for t in a))+
            I(max(t.l for t in b),max(t.h for t in b)))/2
x0,y0=center(0),center(1)
P=[(x-x0,y-y0,a)for x,y,a in rows]

import subprocess,tempfile

M=10**6
def rnd(z):
    x=((z.l+z.h)*M+K)//(2*K)
    assert max(abs(z.l*M-K*x),abs(z.h*M-K*x)) < K
    return x
def floor(z):return z.l*M//K
def normal(t):
    c,s=cs(t)
    return rnd(c),rnd(s)


# All nominal coordinates refer only to the 201-square control.
from decimal import Decimal
D=14707106
ridge=[j for j,(x,y,t) in enumerate(P)if t.h>0]
assert len(ridge)==18
banks={}
for i in range(1,14):
    for j in range(i,14):
        x=i*M-M//2-D//2
        y=j*M+M//2+D//2-14*M
        for sign,u,v in [(1,x,y),(-1,y,x)]:
            p,=[k for k,(a,b,t) in enumerate(P)
                if abs(a.l*M-u*K)<K and abs(b.l*M-v*K)<K and t.l==t.h==0]
            assert abs(P[p][0]*M-u).h<K and abs(P[p][1]*M-v).h<K
            banks[sign,i,j]=p
assert sorted(list(banks.values())+ridge+[0])==list(range(n))
cuts=[42,48,134,145]
cutpairs=[(4,6),(9,11)]
assert sorted(banks[s,i,j] for i,j in cutpairs for s in (-1,1))==cuts
broken={k-7 for a in cutpairs for k in a}
# Designate only one ridge role per opposing pair of teeth.
sites=[]
for z,j in enumerate(ridge):
    x,y,a=P[j]
    b=rnd(x)
    assert abs(y*M-b).h<K
    if z:
        for i in [0,1]:
            assert abs((P[j][i]-P[ridge[z-1]][i])*M-707107).h<K
    mid=(b+M//2)//M
    sites.append((j,b,mid if abs(b-mid*M)<350000 else None))
assert sorted(v for j,b,v in sites if v is not None)==list(range(-6,7))
def plate(W,r,m):
    # All lengths below are in microunits. W is the outward box side.
    # An individual nominal bank coordinate has <1 unit error.
    R=r+1;s=(D-W)//2
    assert (D-W)%2==0 and 0<s<R
    assert 2*R<=207000 and R+105000<=207000
    assert (M+414000)**2<2*M*M
    eta=R-s
    # From a chord through the endpoint center: cos >= M/(M+2*eta).
    # In particular the tilted endpoint's separate offset test
    # line is still in the central plateau.
    c=F(M,M+2*eta)
    assert c>F(97,100) and F(97,100)**2+F(25,100)**2>1
    assert 2*(R+105000)<720000
    # tan <= eta/(s+105000) by reading the inward horizontal or
    # vertical chain on the second parallel test line.
    slope=F(eta,s+105000)
    assert F(M,2)/(1+slope)-eta>=m
    return dict(shift=s,slack=eta,max_abs_tan=str(slope),half=m)
def prepare(m,drop):
    n=64; angles=[pi2*k/n for k in range(-n//2,n//2)]
    assert sm(pi2/(2*n),'.012272')
    out=[]
    for a in angles:
        q=pt('.5')+rat(F(m,M))*rat(F(max(M,floor(2*H(a))-12272),M))
        out.append('%d %d %d'%(*normal(a),floor(q)-48))
    out.append(' '.join(str(floor(pt('.5')+H(pi2*max(k-1,0)/n))-48)for k in range(n//2+1)))
    for j,b,v in sites:
        out.append(f'{b} {v*M if v is not None and not (drop and v in broken) else -1}')
    return '\n'.join(out)
def run(exe,W,r,m,ridge_r,drop=False,g=14):
    # The grid is an outward cover. No occupancy is inferred from sampling.
    w=2*((ridge_r+g-1)//g)
    assert w*g>=2*ridge_r and W%2==0
    data=f'{g} {w} {g*w//2} {(W-13*M)//2} 707107\n'+prepare(m,drop)+'\n'
    s=subprocess.run([exe],input=data,text=True,capture_output=True,check=True,timeout=10)
    path=[list(map(int,row.split()))for row in s.stdout.splitlines()]
    assert len(path)==18
    wmin=path[-1][-1]
    result=dict(width=W,bank_guard=r,ridge_guard=ridge_r,step=w,grid=g,
                guaranteed_half=m,paid=cuts if drop else [],dp=path,minimum_weight=wmin,
                departures_at_least=(wmin+1)//2+(4 if drop else 0))
    if r:result['support']=plate(W,r,m)
    print(W,r,ridge_r,'paid',drop,'weight',wmin,'need',result['departures_at_least'],flush=True)
    return result

def control():
    rows=[]
    for j,(x,y,t) in enumerate(P):
        rows.append((str(Decimal((x*pt('1.0000002')).l)/K),
                     str(Decimal((y*pt('1.0000002')).l)/K),source[j][2]))
    # At the two positive controls all retained teeth trivially
    # contain an almost-unit proxy. This does not rely on a tight wall.
    assert max(abs(p-rat(z)).h for q,a in zip(P,rows)for p,z in zip(q,a))<pt('.000002').l
    for s in (1,-1):
        for k in range(1,14):
            j=banks[s,k,k]
            x,y,t=map(rat,rows[j])
            assert t.l==t.h==0
            assert abs((x-(k-7))*M+s*853560).h<20*K
            assert abs((y-(k-7))*M-s*853560).h<20*K
    return dict(full=physical(rows,'14.70712'),
                matched=physical([p for j,p in enumerate(rows) if j not in cuts],'14.70712'))
def main():
    report=dict(pins=pins,unit=K,step_unit=M,seed=0,stochastic=False,
                donor=n,goal=197,ignored_role=0,ridge_sites=sites,
                paths=[[s,i,j,idx]for (s,i,j),idx in banks.items()],controls=control())
    with tempfile.TemporaryDirectory()as d:
        exe=Path(d)/'ridge'
        subprocess.run(['g++','-O3','-std=c++17',str(here/'ridge.cpp'),'-o',str(exe)],check=True)
        checks={}
        for name,W,r,m,t in [
            ('wide',14707120,0,499980,100000),
            ('incumbent',14535540,100000,449000,120000),
            ('material',14530534,100000,458000,140000),
            ('tight',14530534,90000,493000,100000)]:
            for drop in (False,True):
                row=run(exe,W,r,m,t,drop)
                if name=='wide':assert row['minimum_weight']==0
                else:assert row['departures_at_least']>4
                checks[name+('_four' if drop else '')]=row
        report['checks']=checks
    file=Path(sys.argv[1])if len(sys.argv)>1 else here/'receipt.json'
    file.write_text(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    stats=[resource.getrusage(k)for k in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    print(sha(file),'CPU',sum(s.ru_stime+s.ru_utime for s in stats),'MaxRSS KiB',max(s.ru_maxrss for s in stats))
if __name__=='__main__':main()

