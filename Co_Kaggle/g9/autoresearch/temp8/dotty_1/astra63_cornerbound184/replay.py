"""n183 to n184: simultaneous southwest terminal guards."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib

from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here.parent/'astra63_recoverbound298'))
from verifier import K,cs,rat,pt,F,H,sm,I,big,pi2
assert __debug__
def locate(f):
    name=str(f)
    return Path('submissions')/name if name=='submission_13.csv' else (here.parent/name.removeprefix('dotty_1/') if name.startswith('dotty_1/') else Path(f))
def sha(f):return hashlib.sha256(locate(f).read_bytes()).hexdigest()
pins={
    'dotty_1/astra63_recoverbound298/verifier.py':'240edc7168aacb4705d88a492b9ff98f24a61375ad6426e11005fe8b3b9b8fde',
    'autoresearch/common/official_v20.ipynb':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
    'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
    'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
    'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',

}

for name,digest in {
 'cross_axis':'eb37d6c92ca0d9499c0182b3d18ac6d30455c77d57fd37e97907c9dc494e8012',
 'cross_secant':'0916c2f8915e85c3c71e2180f0c9ff24ac0e756557821276cb49d364060821e8',
 'cross_south':'eb96ce8712066d0d70f1d66f384a274bd69f1b8fdb5eb9fe8185f4fc0f6082a0',
 'held':'87081f7263a023e420373ff61f40a95cdc89a0d1713bf8b088803ac97a25c687',
 'same_axis':'01d4959e271464aa22c4ffc9a2b264c5a52a6d9608e6cf905de05ab25e19e775',
 'same_secant':'94c722c6020643f7bf7d6b0ec3a54df4583cfa0fecfd4e9cff2a765ec51beaed',
 'same_south':'83a10f00439708ea6d496f73e32dca07c5cdb348a7547cc21a092c5c1cbb2d28',
}.items():
    length=183 if name=='held' else (179 if 'secant' in name else 180)
    pins[f'dotty_1/astra63_corner184/{name}/assembly_{length}_13.99990.csv']=digest

assert all(sha(k)==v for k,v in pins.items())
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

import math,collections,resource,time,itertools



n=183
with locate('submission_13.csv').open() as f:
    source=[tuple(r[h] for h in ('x','y','angle')) for r in csv.DictReader(f) if r['n']==str(n)]
assert len(source)==n
rows=[tuple(map(rat,t)) for t in source]
p=[r[:2]for r in rows]

def center(k):
 return (I(min((q[k]-H(q[2])).l for q in rows))+I(max((q[k]+H(q[2])).h for q in rows)))/2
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
D=Path('dotty_1/astra63_cornerbound184')
def arms():
 return [[(pt('2.662984'),pt('3.687633'),Q[112][2]),(pt(bx),pt(by),Q[112][2]),(pt(ux),pt('5.835'),Q[j][2])]for bx,by,ux,j in [('2.667850','4.789828','3.346862',8),('2.691012','4.80044','3.316968',112)]]

def alt():
 for ia in range(2):
    for j in range(2):
        X=arms()[j];P1,P2,P3=X
        b,c=([pt('2.63308984'),pt('4.97029985')] if ia else [pt('2.50015641'),pt('4.85046027')])
        X[1]=(b,c,Q[8][2] if ia else pt(0))
        X[2]=(P3[0],pt((['5.78580056','6.01384186']if ia else ['5.76162120','5.85937286'])[j]),P3[2])
        yield X

def fits(Z,exe,tests):
    raw=table(Z,G,5000,5000)
    out={}
    for title,k,step,y0,y1,arm,a,b in tests:
        c=3000000
        assert step>0 and (step*8)**2*2<M*M
        assert 500000<=y0<y1<=13500000
        assert not arm or (a-y0)%step==(b-y0)%step==(c-M//2)%step==0
        r=subprocess.run([exe],input=f'{step} {k} '+raw+f'{y0} {y1} {c} {a} {b} {arm}\n',
                         check=True,timeout=10,capture_output=True,text=True)
        s=r.stdout.split(); result={u:int(v)for u,v in zip(s[::2],s[1::2])}
        assert result['unresolved']==0
        out[title]=dict(excluded=k,step=step,limits=[y0,y1,c,a,b,arm],details=result)
    return out

from decimal import Decimal
def corner_controls():
    tests=[]
    for name in ['held','cross_secant','same_secant','cross_south','same_south','cross_axis','same_axis']:
        path=next(r for r in pins if 'astra63_corner184/'+name+'/' in r)
        with locate(path).open()as f:
            q=[tuple(r[h]for h in ('x','y','angle')) for r in csv.DictReader(f)]
        centered=[(str(Decimal(x)-7),str(Decimal(y)-7),t)for x,y,t in q]
        r=physical(centered,'14')
        assert all(F(v['side'])<F('13.9999')for v in r['v20'].values())
        loc=[tuple(map(rat,t))for t in q]
        host=[Q[i]for i in range(183) if i not in G]
        err=max(abs(x-y).h for p,u in zip(host,loc)for x,y in zip(p,u))
        assert err<pt('.00006').l
        r['max_anchor_error']=err
        tests.append((name,r,loc[172:175]))
    return tests
def lmax(a,b):
    return I(max(a.l,b.l),max(a.h,b.h))
def cover(p,d):
    x,y,a=p
    d=pt(d)
    dy=lmax(abs(y-pt('4.75')),abs(y-pt('4.35')))+d
    dx=lmax(abs(x-pt('2.46')),abs(x-3))+d
    assert big(y-d,'4.75') or sm(y+d,'4.35')
    sq=dx*dx+dy*dy
    assert sm(sq,1)
    return dict(radius=d.h,max_distance2=sq.h)

def gates():
    # If the obligatory west-center x were <=2.46, one of the held
    # #4 and #117 disks must intersect its inscribed disk.
    checks=[]
    for j,left,right in [(4,'.5','1.4'),(117,'1.4','2.46')]:
        x,y,a=Q[j]
        dx=lmax(abs(x-pt(left)),abs(x-pt(right)))+pt('.005')
        dy=lmax(abs(y-pt('4.35')),abs(y-pt('4.75')))+pt('.005')
        sq=dx*dx+dy*dy;assert sm(sq,1)
        checks.append(sq.h)
    # uniqueness of W, and the x departure of the required east seat
    assert 540**2+400**2<1000**2 and 759**2+650**2<1000**2
    west8=cover(Q[8],'.1084')
    north111=cover(Q[111],'.0198')
    x,y,a=Q[8];u,v,b=Q[111]
    # At .110, the #8-like center must itself be W if present.
    dx=lmax(abs(x-pt('2.46')),abs(x-3))+pt('.110')
    dy=lmax(abs(y-pt('4.35')),abs(y-pt('4.75')))+pt('.110')
    assert sm(dx*dx+dy*dy,1)
    # Thus 4.35 <= y8 <= Q8.y+.110. A simultaneous center near 111
    # must be north of it and its distance is bounded again.
    assert big(v-pt('.040'),y+pt('.110'))
    dx=abs(u-x)+pt('.150');dy=v+pt('.040')-pt('4.35')
    sq=dx*dx+dy*dy;assert sm(sq,1)
    return dict(west_x_stops=checks,exclusion8=west8,exclusion111=north111,
                coupled={'d8':'.110','d111':'.040','distance2_max':sq.h})
def main():
    report=dict(pins=pins,unit=K,step_unit=M,seed=0,stochastic=False,
                W=14,n=183,goal=184,guard='.005',released=G,proof=gates())
    upper=13500000;lo=500000;pitch=50000
    broad=[
        ('lower',6,pitch,lo,upper,-1,4350000,4200000),
        ('upper',7,pitch,lo,upper,1,4750000,4200000),
        ('east_obligation',7,pitch,lo,upper,1,4200000,5000000),
        ('corridor',3,25000,4200000,5000000,0,0,0),
        ('south_obligation',8,pitch,4000000,upper,0,0,0),
        ('south_tip',5,pitch,lo,3600000,0,0,0)]
    with tempfile.TemporaryDirectory()as d:
        exe=Path(d)/'port'
        subprocess.run(['g++','-O3','-march=native','-std=c++17',str(here/'port.cpp'),'-o',str(exe)],check=True)
        broad_r=fits(Q,exe,broad)
        print(broad_r,flush=True)
        report['broad']=broad_r
        report['controls']={}
        B=arms()
        R=list(alt())
        refs=dict(cross_secant=B[0],same_secant=B[1],cross_axis=R[0],same_axis=R[1],cross_south=R[2],same_south=R[3])
        for name,r,trio in corner_controls():
            report['controls'][name]=r
            if name=='held':continue
            base=refs[name]
            err=max(abs(x-y).h for p,u in zip(base,trio)for x,y in zip(p,u))
            assert err<pt('.000005').l
            r['max_pin_error']=err
            r['pins']=[[rnd(a)for a in p]for p in base]
            radius=('.0398' if name=='cross_secant' else '.0504')if 'secant' in name else ('.1004' if 'axis' in name else '.2020')
            r['any_angle_B']=cover(trio[1],radius)
            t=10000 if 'secant' in name else 30000
            expected=4 if 'secant' in name else 5
            assert r['n']==175+expected
            res=fits(Q+base,exe,[(name,expected+1,t,lo,upper,0,0,0)])[name]
            r['cap']=res
            print(name,r['n'],res['details'],flush=True)
    file=Path(sys.argv[1])if len(sys.argv)>1 else here/'receipt.json'
    file.write_text(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    stats=[resource.getrusage(k)for k in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    print(sha(file),'CPU',sum(s.ru_stime+s.ru_utime for s in stats),'MaxRSS KiB',max(s.ru_maxrss for s in stats))
if __name__=='__main__':main()

