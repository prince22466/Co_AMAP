"""n66: the rational L-collar. Exact held/free chart plus core-only markers. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib
import subprocess,tempfile
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here))
from verifier import K,cs,rat,pt,F,H,sm,I,big,pi2,endpoints,table,free,poses
assert __debug__
def locate(f):
    if f=='submission_13.csv':return next(p for p in (Path(f),Path('submissions')/f) if p.is_file())
    if str(f).startswith('dotty_1/'):return here.parent/str(f).removeprefix('dotty_1/')
    return Path(f)
def sha(f):return hashlib.sha256(locate(f).read_bytes()).hexdigest()
pins={
    'autoresearch/common/official_v20.ipynb':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
    'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
    'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
    'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
    'dotty_1/astra63_collar66/plain/assembly_65_8.65185.csv':'a67c0019f318bdf4d7ca473478ef3f3dcb65db1d3788340af58e6d8a55b78922',
    'dotty_1/astra63_collar66/linked/assembly_65_8.65185.csv':'7b760efac47194c8081cbe1f196e43aa5fd3072830867edc02f0236c891543ff',
}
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


gate='8.651854249492387'
def physical(rows):
    n=len(rows)
    data=[tuple(map(rat,p))for p in rows]
    assert all(sm(abs(a),'.8')for x,y,a in data)
    W=pt(gate);wall=gap=10*K
    for i,(x,y,a)in enumerate(data):
        h=H(a)
        wall=min(wall,(x-h).l,(y-h).l,(W-x-h).l,(W-y-h).l)
        for e in data[:i]: gap=min(gap,distance((x,y,a),e)[0])
    assert min(wall,gap)>K//10**7,(wall,gap)
    routes=audit(rows)
    assert all(v['why']=='ok'and F(v['side'])<F(gate)for v in routes.values())
    signs=[sum(F(a)<0 for x,y,a in rows),sum(F(a)>0 for x,y,a in rows)]
    return dict(n=n,v20=routes,min_raw_gap=gap,wall=wall,scale=K,pairs=n*(n-1)//2,negative_positive=signs,upright=n-sum(signs))





Q=poses()
held=[i for i in range(50)if i not in free]
core=[i for i,(x,y,a)in enumerate(Q)if big(a,'.6')]
assert core==list(range(17,27))+list(range(44,50))
assert len(held)==37 and set(core)<=set(held)
assert all(sm(abs(Q[i][2]-pt('.6435011087932841')),'1e-14')for i in core)

cutsX=[500000,2478000,4435000,6380000]
cutsY=[500000,2478000,4441000,6400000]
maxx=8151855
rects=[(a,b,cutsY[-1],maxx)for a,b in zip(cutsX,cutsX[1:])]
rects+=[(cutsX[-1],maxx,a,b)for a,b in zip(cutsY,cutsY[1:])]
rects+=[(cutsX[-1],maxx,cutsY[-1],maxx),(cutsX[0],cutsX[-1],cutsY[0],cutsY[-1])]

def control(name):
    f=next(k for k in pins if '/'+name+'/' in k)
    with locate(f).open()as csvfile:
        rows=[tuple(p[h]for h in ('x','y','angle'))for p in csv.DictReader(csvfile)]
    assert len(rows)==65
    mx=max(abs(rat(a)-b).h for row,i in zip(rows,held) for a,b in zip(row,Q[i]))
    assert mx<K//250000
    hist=[0]*8
    for x,y,a in rows[37:]:
        X,Y=F(x)*10**6,F(y)*10**6
        where=[i for i,(l,r,b,t)in enumerate(rects)if l<X<r and b<Y<t]
        assert len(where)==1
        hist[where[0]]+=1
    assert hist==[4]*7+[0]
    out=physical(rows)
    out.update(held_max_error=mx,free_occupancy=hist)
    return out

def marker(d,z,p,q,t):
    D,Z,P,Qy,T=map(pt,(d,z,p,q,t))
    assert sm(2*H(T)*Z,1)
    for h in [P,Qy]:
        assert sm(h,Z) and big(h+8*Z,'8.651855')
    hits={}
    for i in core:
        x,y,a=Q[i]
        c,s=cs(a)
        for j in range(8):
            for k in range(8):
                A=P+j*Z-x;B=Qy+k*Z-y
                u,v=abs(c*A+s*B),abs(c*B-s*A)
                r=max((u+D*v).h,(v+D*u).h)+(pt('1.415')*D).h
                if 2*r<K:
                    assert 8*j+k not in hits
                    hits[8*j+k]=[i,K//2-r]
    assert len(hits)>=15
    return dict(pitch=z,phase=[p,q],held_radius=d,outsider_radians=t,hits=hits,
                guaranteed_core_hits=len(hits),scale=K)
def markers():
    # If two .994 grids both missed then the center is in both blind windows.
    # A shift by one whole cell is impossible by length; no shift is impossible
    # by the projection along the nearer of the two axes.
    z=pt('.994');r=pt('.9935')-pt('.700')
    assert sm(2*(z-r)*(z-r),1)
    assert big(z-r,2*z-pt('1.414'))
    return [marker('.012','.994',p,p,'.006')for p in ('.700','.9935')]+[
        marker('.012','.966','.9567','.9658','.035'),
        marker('.004','.962','.9615','.9615','.040')]

def guards():
    out=[]
    tbl=table(Q,free,12000,12000)
    with tempfile.TemporaryDirectory()as d:
        exe=Path(d)/'verify'
        subprocess.run(['g++','-std=c++17','-O3',str(here/'verify.cpp'),'-o',str(exe)],check=True)
        for i,rec in enumerate(rects):
            cap=0 if i==7 else 4
            raw=endpoints()+' '.join(map(str,rec))+f' 45000 {cap+1} '+tbl
            t=subprocess.run([exe],input=raw,capture_output=True,text=True,check=True)
            words=t.stdout.split()
            assert words[::2]==['coarse','fine','refines','dfs','depth','cliques','exact','unresolved']
            stats=dict(zip(words[::2],map(int,words[1::2])))
            assert stats['unresolved']==0
            out.append(dict(rect=rec,scale=10**6,cap=cap,stats=stats))
    assert sum(o['cap']for o in out)+len(held)==65
    return out

result=dict(pins=pins,gate=gate,relaxed='8.651855',held_ids=held,released=free,
            controls={k:control(k)for k in ('plain','linked')},markers=markers(),core_ids=core,
            free_charts=guards(),held_radius='.012',upper=65,lower=65)
out=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
print(sha(out))

