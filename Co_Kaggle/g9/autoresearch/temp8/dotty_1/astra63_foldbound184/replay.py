"""n182→184: opposite hinge orientation and shoulder releases. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,tempfile,subprocess,csv,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here))
from verifier import free,crown,shoulder,poses,table,K,cs,rat,pt,F,H,sm,I,pi2
assert __debug__
def locate(f):
    if f=='submission_13.csv':return next(p for p in (Path(f),Path('submissions')/f) if p.is_file())
    if str(f).startswith('dotty_1/'):return here.parent/str(f).removeprefix('dotty_1/')
    return Path(f)
def sha(f):return hashlib.sha256(locate(f).read_bytes()).hexdigest()
pins={
    'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
    'autoresearch/common/official_v20.ipynb':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
    'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
    'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
    'dotty_1/astra63_fold184/fold/assembly_179_13.99500.csv':'efacd41ff5afcc29ca7a5986fe936b3bdcd1a9d9e9aba60a7ac8f3384d8176a6',
    'dotty_1/astra63_fold184/straight/assembly_182_13.99500.csv':'bda16c3ac8f3b8ba6a0a7770fa7f423bc1c29db86272ba57dd5fe0a453c7691b',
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


gate='13.995'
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




def throat(Q):
    # The C++ replay independently bounds any throat y between the two centers.
    low,high=Q[148],Q[88]
    eta=pt('.0005')
    dxdy=I(-eta.h,eta.h)
    maxheight=(high[1]-low[1]+2*eta).h
    assert (low[1]+eta).h<7*K and (high[1]-eta).l>9*K
    def needs(q,sign,a):
        x,y,b=q
        b=b+dxdy
        R=pt('.5')+H(a-b)
        axes=[]
        for t in (a,b):
            c,s=cs(t)
            axes.extend([(c,s),(-s,c),(-c,-s),(s,-c)])
        def endpoint(X):
            d=(pt(X)-x+dxdy)*sign
            assert sm(abs(d),'.4')
            minheight=10*K
            for u,v in axes:
                if v.h<=0:continue
                rhs=R-u*d
                assert rhs.l>0
                minheight=min(minheight,rhs.l*K//v.h)
            return minheight
        return [endpoint(t)for t in ('2.25','2.61')]
    margin=10*K
    assert sm(pi2/2,'.786')
    for k in range(-393,393):
        a=I(k*K//500,(k+1)*K//500)
        u=needs(low,1,a)
        v=needs(high,-1,a)
        margin=min(margin,min(r+s-maxheight for r,s in zip(u,v)))
    assert margin>0,margin
    return dict(angle_cells=786,throat_x=['2.25','2.61'],maxheight=maxheight,margin=margin,scale=K)

def control(Q,name):
    f=next(k for k in pins if '/'+name+'/' in k)
    with locate(f).open()as csvfile:
        rows=[tuple(p[h]for h in ('x','y','angle'))for p in csv.DictReader(csvfile)]
    assert len(rows)==(179 if name=='fold'else 182)
    held=[q for j,q in enumerate(Q)if j not in free]
    assert len(held)==173
    mx=max(abs(rat(a)-b).h for row,q in zip(rows,held) for a,b in zip(row,q))
    assert mx<K//250000
    out=physical(rows)
    out['held_error_max']=mx
    if name=='fold':
        X=[F(x)for x,y,a in rows[173:]]
        assert sum(x<F('2.25')for x in X)==sum(x>F('2.61')for x in X)==3
    return out

def guard(exe,Q,hand,narrow=False):
    if narrow:
        paid,k,w=free,4,30000
    elif hand:
        paid,k,w=free,5,40000
    else:
        paid,k,w=free+shoulder,14,75000
    raw=f'{hand} {w} {k} '+table(Q,paid,500 if narrow else 5000)
    out=subprocess.run([exe],input=raw,capture_output=True,text=True,check=True)
    words=out.stdout.split()
    assert words[::2]==['coarse','fine','middle','refines','dfs','depth','cliques','exact','unresolved']
    stats=dict(zip(words[::2],map(int,words[1::2])))
    assert stats['unresolved']==0
    print(hand,stats,flush=True)
    return dict(held=len(Q)-len(paid),free_cap=k-1,stats=stats,geometry_sha256=hashlib.sha256(raw.encode()).hexdigest())

assert len(set(crown+free))==30 and all(j in crown for j in shoulder)
A,B=poses(False),poses(True)
controls={'straight':control(A,'straight'),'folded':control(B,'fold')}
result=dict(pins=pins,gate=gate,held_xy_rad='.005',hinge=free,crown=crown,shoulder=shoulder,
            controls=controls,throat=throat(B),narrow_held_xy_rad='.0005',narrow_folded_9_cap=179,folded_9_cap=181,straight_9_cap=182,both_13_cap=182)
with tempfile.TemporaryDirectory()as tmp:
    exe=Path(tmp)/'verify'
    subprocess.run(['g++','-std=c++17','-O3',here/'verify.cpp','-o',exe],check=True)
    result['straight_13']=guard(exe,A,0)
    result['folded_13']=guard(exe,B,0)
    result['folded_left']=guard(exe,B,-1)
    result['folded_right']=guard(exe,B,1)
    result['narrow_folded_left']=guard(exe,B,-1,True)
    result['narrow_folded_right']=guard(exe,B,1,True)
out=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
print(sha(out))

