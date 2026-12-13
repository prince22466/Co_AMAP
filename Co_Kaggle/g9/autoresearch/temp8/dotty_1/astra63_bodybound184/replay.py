"""S13 n183 -> n184 southwest terminal packing. Opposite shoulders and non-rigid three-seat train."""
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



n=183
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
Q=[(x+pt(7),y+pt(7),a)for x,y,a in P]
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

def table(Q,paid,guard,turn):
    n=64
    ids=[j for j in range(len(Q))if j not in paid]
    angles=[pi2*k/n for k in range(-n//2,n//2)]
    radfree=pi2/(2*n)
    assert sm(radfree,'.012272')
    def r(a,d):
        z=abs(a)
        if z.h>pi2.l//2:z=abs(pi2-z)
        assert z.h<=pi2.h//2+100
        return pt('.5')+H(I(max(0,(z-d).l)))
    dr=rat(F(turn,M))
    out=[f'{n} {len(ids)}']
    for a in angles:
        out.append('%d %d %d'%(*normal(a),floor(H(a))-13000))
    out.append(' '.join(str(floor(r(pi2*k/n,2*radfree))-48) for k in range(n//2+1)))
    for j in ids:
        x,y,t=Q[j]
        assert sm(abs(t),'.8') and sm(max((abs(x),abs(y)),key=lambda z:z.h),'17')
        out.append('%d %d %d %d %d %d'%(rnd(x),rnd(y),*normal(t),guard,turn))
        out.append(' '.join('%d %d'%(floor(r(t-a,dr+radfree))-48,floor(r(t-a,dr+radfree))-48) for a in angles))
    return '\n'.join(out)+'\n'



G=[7,8,9,10,11,111,112,113,114,118,141]


split=[tuple(map(pt,t)) for t in [('2.5001564106918375','4.6','0'),('3.5001564106918375','4.6','0')]]
dn=[500,4600];up=[4600,13500]
import functools

row=[119,120,*range(98,105)]
B=[12,115,182]+row
rail=[181,176,177]
def segment(l,r):return str(l*1000)+' '+str(r*1000)

phase=tuple([75,225,375,525,675,825,975])
@functools.lru_cache(None)
def source_table(g=5000,r=5000):
    a=table(Q+split,[],g,r).splitlines()
    return [a[1:66]]+[a[j:j+2] for j in range(66,len(a),2)]
@functools.lru_cache(None)
def sector(j,z,cxy=90000,crad=20000):
    x,y,a=Q[j]
    c,s=cs(a);z=pt(z)/1000
    return table([(x-s*z,y+c*z,a)],[],cxy,crad).splitlines()[-2:]
def steer(phases=(phase,phase,phase), extra=(),released=B,specs=None):
    if specs is None:specs={}
    fixed=[j for j in range(185)if j not in G+list(released)+rail]
    out=source_table()[0][:]
    assert len(fixed)==159 and len(phases)==3
    for j in fixed:
        out.extend(source_table(*specs.get(j,()))[j+1])
    for j,zs in zip(rail,phases):
       for z in zs:
          out.extend(sector(j,z,*specs.get(j,())))
    return f'64 {(len(out)-65)//2}\n'+'\n'.join(out)+f'\n{len(fixed)} 3 '+ ' '.join(map(str,map(len,phases)))+'\n'

def band(i,k=3,m=1):
 return (phase[max(0,i-k):i+m+1],(phase[i],),phase[max(0,i-m):i+k+1])

from decimal import Decimal
paths={'direct':'dotty_1/astra63_body184/body_115_182/assembly_181_13.99990.csv',
       'half':'dotty_1/astra63_body184/body_115_182_train/assembly_181_13.99990.csv'}
def literals(which):
    with open(locate(paths[which]))as f:
        return [tuple(r[k]for k in ('x','y','angle'))for r in csv.DictReader(f)]
def centered(R):
    return [(str(Decimal(x)-7),str(Decimal(y)-7),t)for x,y,t in R]
def jctrl():
    R=literals('direct')
    keep=[j for j in range(183) if j not in G+[12,115,182]]
    # Diagnostic departure without payment of #119.
    u,v,t=Q[177]
    c,s=cs(t)
    def shifted(a):return str(Decimal((((a-pt('.0000535'))*pt('1.0000002')+pt('.000001')).l))/K)
    R[keep.index(177)]=(shifted(u-s*pt('.70')),shifted(v+c*pt('.70')),source[177][2])
    del R[keep.index(119)]
    return R

pins[paths['direct']]='d1d2fae7dd574daafec8e7c071e262bf50788e8e89ab40811280edbccea95032'
pins[paths['half']]='b1bd7697639a3f243debf02b26a249e992e6be74081c4177276cdfd14a0edfa0'
assert all(sha(locate(k))==v for k,v in pins.items())
def calibrate():
    result={}
    for mode in ('direct','half','jump'):
        rows=jctrl() if mode=='jump' else literals(mode)
        placed=[tuple(map(rat,t)) for t in rows]
        expected=[]
        if mode=='half':
            ids=[j for j in range(183) if j not in G+B+rail]
            # In this arm the train follows the 157 anchors, terminals,
            # 5+5 ordinary returns and the transferred #12.
            cin={j:i for i,j in enumerate(ids)}
            cin.update({j:170+i for i,j in enumerate(rail)})
        else:
            ids=[j for j in range(183) if j not in G+[12,115,182]+([119]if mode=='jump'else [])]
            cin={j:i for i,j in enumerate(ids)}
        for j in range(183):
            if j in G+B:continue
            u,v,t=Q[j]
            if j in rail:
                d=pt('.5')if mode=='half'else pt('.7')if mode=='jump'and j==177 else pt(0)
                c,s=cs(t);u-=d*s;v+=d*c
            expected.append((cin[j],(u,v,t)))
        expected.extend((len(ids)+i,x) for i,x in enumerate(split))
        matched={i for i,t in expected}
        assert len(expected)==len(matched)==162
        err=max(abs(x-y).h for i,r in expected for x,y in zip(r,placed[i]))
        assert err<pt('.00006').l
        census=[0,0,0]
        for j,(x,y,t)in enumerate(placed):
            if j not in matched:
                census[0 if sm(y,'4.6')else 1 if sm(x,'4.9')else 2]+=1
        cr=physical(centered(rows),'14')
        assert all(F(v['side'])<F('13.9999')for v in cr['v20'].values())
        assert sum(census)+162==len(rows)
        cr.update(max_error=err,counts=census)
        print(mode,len(rows),census,flush=True)
        result[mode]=cr
    return result

def count(exe,objects,Y,k,step,left=500,right=13500):
    raw=f'{step} {k} '+objects+f'{Y[0]*1000} {Y[1]*1000}\n'+segment(left,right)+'\n'
    s=subprocess.run([exe],input=raw,check=True,text=True,capture_output=True,timeout=20).stdout.split()
    r={a:int(b) for a,b in zip(s[::2],s[1::2])}
    if k:
        assert r['unresolved']==0
        r['cap']=k-1
    else:
        dx=r['xh']-r['xl'];dy=r['yh']-r['yl']
        assert r['cells']>0 and 0<=dy<M
        r['cap']=next(c for c in range(1,11)if dx*dx<c*c*(M*M-dy*dy))
    r.update(step=step,x=[left,right],y=Y)
    return r
def grade(exe,i,coupled):
    # Middle position chooses one band. Retain the whole allowed
    # union of both neighboring roles, not just one representative.
    profile=band(i,4,1)if not coupled else ((phase[i],),)*3
    a=steer(profile)
    south=count(exe,a,dn,7 if i<3 or coupled else 8,50000)
    nw=count(exe,a,up,7,35000 if i<3 else 50000,right=4900)
    east=count(exe,a,up,0,10000,left=4900)
    caps=[z['cap'] for z in (south,nw,east)]
    assert sum(caps)<=21 and (not coupled or sum(caps)<=20)
    print(i,coupled,caps,162+sum(caps),flush=True)
    return dict(band=i,centers_milli=profile,south=south,northwest=nw,east=east,total=162+sum(caps))

def main():
    report=dict(pins=pins,unit=K,step_unit=M,seed=0,stochastic=False,
                W=14,n=183,goal=184,guard='.005',original_open=G,released=B,
                mobile=rail,terminals_microunits=[[rnd(t)for t in s]for s in split],
                controls=calibrate())
    assert len(set(G+B+rail))==26
    # Check the only facts about the source separation used in
    # comparing two neighboring pitch variables. Norm of error
    # below 2e-7 follows already coordinatewise from these checks.
    diff=[]
    for i,j in zip(rail,rail[1:]):
        x,y,a=Q[i];u,v,b=Q[j];c,s=cs(a)
        assert a.l==a.h==b.l==b.h
        h=max(abs(u-x+s).h,abs(v-y-c).h)
        assert h<pt('.0000001').l
        diff.append(h)
    assert 2*30000**2<42427**2
    assert 75000+15000<=90000
    report['separation_errors']=diff
    with tempfile.TemporaryDirectory()as d:
        exe=Path(d)/'body'
        subprocess.run(['g++','-O3','-std=c++17',str(here/'body.cpp'),'-o',str(exe)],check=True)
        report['independent']=[grade(exe,i,False)for i in range(7)]
        report['together_middle']=[grade(exe,i,True)for i in (2,3)]
    file=Path(sys.argv[1])if len(sys.argv)>1 else here/'receipt.json'
    file.write_text(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    stats=[resource.getrusage(k)for k in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    print(sha(file),'CPU',sum(s.ru_stime+s.ru_utime for s in stats),'MaxRSS KiB',max(s.ru_maxrss for s in stats))
if __name__=='__main__':main()

