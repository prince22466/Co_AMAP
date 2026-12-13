"""n131→132: unrestricted junction and shoulder replacements. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,tempfile,subprocess,csv,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here))
from verifier import A,B,S,poses,table,K,cs,rat,pt,F,H,sm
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
    'dotty_1/astra63_junction132/loop/assembly_131_11.97105.csv':'85f45cb4d3540ed56af5c110b12aa6a0ce6cf321746ac6a3d928e79c9ae3f323'}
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


gate='11.97104838'
def physical(rows):
    n=len(rows)
    data=[tuple(map(rat,p))for p in rows]
    assert all(sm(abs(a),'.8')for x,y,a in data)
    W=pt(gate);wall=gap=10*K
    for i,(x,y,a)in enumerate(data):
        h=H(a)
        wall=min(wall,(x-h).l,(y-h).l,(W-x-h).l,(W-y-h).l)
        for e in data[:i]: gap=min(gap,distance((x,y,a),e)[0])
    assert min(wall,gap)>K//10**7
    routes=audit(rows)
    assert all(v['why']=='ok'and F(v['side'])<F(gate)for v in routes.values())
    signs=[sum(F(a)<0 for x,y,a in rows),sum(F(a)>0 for x,y,a in rows)]
    return dict(n=n,v20=routes,min_raw_gap=gap,wall=wall,scale=K,pairs=n*(n-1)//2,negative_positive=signs,upright=n-sum(signs))


with locate(next(k for k in pins if '/loop/' in k)).open()as f:
    loop=list(csv.DictReader(f))
assert [int(a['square_id'])for a in loop]==list(range(131))
rows=[tuple(p[h]for h in ('x','y','angle'))for p in loop]
witness=physical(rows)
Q=poses()
free=A+B+S
assert len(set(free))==10
holds=[j for j in range(131) if j not in free]
delta=[max(abs(rat(u)-v).h for j in holds for u,v in [(rows[j][k],Q[j][k])]) for k in range(3)]
assert max(delta)<K//100000
witness['max_abs_held_error_xyz']=delta
pods=[[j for j in free if l<F(rows[j][0])<r]for l,r in [(0,F('5.3')),(F('5.3'),F('6.4')),(F('6.4'),12)]]
assert pods[:2]==[[112],[113]] and len(pods[2])==8
witness['free_pods']=pods
raw='50000 11 '+table(Q,free)
with tempfile.TemporaryDirectory()as tmp:
    exe=Path(tmp)/'verify'
    subprocess.run(['g++','-std=c++17','-O3',here/'verify.cpp','-o',exe],check=True)
    out=subprocess.run([exe],input=raw,capture_output=True,text=True,check=True)
print(out.stdout,end='')
lines=out.stdout.splitlines()
assert len(lines)==4 and all(l.startswith('left ')for l in lines[:2])
bounds=[list(map(int,l.split()[1:]))for l in lines[:2]]
for l,r,b,t in bounds:
    assert r>=l and t>=b and (r-l)**2+(t-b)**2<10**12
words=' '.join(lines[2:]).split()
assert words[::2]==['coarse','fine','dfs','depth','cliques','exact','unresolved']
stats=dict(zip(words[::2],map(int,words[1::2])))
assert stats['unresolved']==0 and stats['depth']==9 and stats['cliques']>0
result=dict(pins=pins,material=gate,wall_relaxation='11.976049',free=free,held=len(holds),held_xy_rad='.010',
            free_angles='all',witness=witness,proof=stats,left_bounds_microunits=bounds,
            right_cap=8,full_cap=131,geometry_sha256=hashlib.sha256(raw.encode()).hexdigest())
out=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
print(sha(out))

