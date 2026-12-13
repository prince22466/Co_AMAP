"""n52: two-handed fork. Full-domain all-angle occupancy checks. Run from temp8."""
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
    if f=="submission_13.csv":return Path("submissions")/f
    if str(f).startswith("dotty_1/"):return here.parent/str(f).removeprefix("dotty_1/")
    return Path(f)
def sha(f):return hashlib.sha256(locate(f).read_bytes()).hexdigest()
pins={
    'autoresearch/common/official_v20.ipynb':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
    'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
    'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
    'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
    'dotty_1/astra63_fork52/same/assembly_50_7.70211.csv':'e2efc2d2d9b42189b4736076bc6ff566ab5a3e38e9565ba624c354c380a21806',
    'dotty_1/astra63_fork52/opposite/assembly_50_7.70211.csv':'d9bb38a257bfd0518184919a61b2bf92f550ad980a5d4e90fa399e505db81a9c',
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


gate='7.7021067811865532'
def physical(rows):
    n=len(rows)
    data=[tuple(map(rat,p))for p in rows]
    assert all(sm(abs(a),'1.49')for x,y,a in data)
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






hinges=[21,22,48,49]
charts=[('six',free,70000,20000,55000,7),
        ('ten',free+hinges,8000,8000,50000,11),
        ('wide',free+hinges,40000,20000,80000,12)]

def control(name,opposite):
    f=next(k for k in pins if '/'+name+'/' in k)
    with open(locate(f))as csvfile:
        rows=[tuple(p[h]for h in ('x','y','angle'))for p in csv.DictReader(csvfile)]
    assert len(rows)==50
    Q=poses(opposite)
    data=[tuple(rat(t)for t in row)for row in rows]
    matches={}; remaining=set(range(len(data)))
    for i,(x,y,a)in enumerate(Q):
        if i in free:continue
        near=[]
        for j in sorted(remaining):
            u,v,t=data[j]
            xy=max(abs(x-u).h,abs(y-v).h)
            rad=min(abs(a-t+k*pi2).h for k in range(-2,3))
            if xy<=pt('.07').l and rad<=pt('.02').l:near.append((j,xy,rad))
        assert len(near)==1,(i,near)
        j,xy,rad=near[0];remaining.remove(j)
        matches[i]=[j,xy,rad]
    assert len(remaining)==6
    out=physical(rows)
    out.update(held_matches=matches,free_rows=sorted(remaining),
               free_upright=sum(F(rows[j][2])==0 for j in remaining),
               chart_errors={})
    for key,paid,g,t,ww,k in charts:
        err=[max(r[j]for i,r in matches.items()if i not in paid)for j in (1,2)]
        out['chart_errors'][key]=dict(max_xy=err[0],max_rad=err[1],
                   qualifies=err[0]*10**6<=g*K and err[1]*10**6<=t*K)
    return out

def guards():
    out=[]
    with tempfile.TemporaryDirectory()as d:
        exe=Path(d)/'verify'
        subprocess.run(['g++','-std=c++17','-O3',str(here/'verify.cpp'),'-o',str(exe)],check=True)
        for key,paid,g,t,w,goal in charts:
            for op in (False,True):
                Q=poses(op)
                raw=endpoints()+f'500000 7207108 500000 7207108 {w} {goal} '+table(Q,paid,g,t)
                run=subprocess.run([exe],input=raw,capture_output=True,text=True,check=True)
                words=run.stdout.split()
                assert words[::2]==['coarse','fine','refines','dfs','depth','cliques','exact','unresolved']
                stats=dict(zip(words[::2],map(int,words[1::2])))
                assert stats['unresolved']==0
                out.append(dict(chart=key,opposite=op,scale=10**6,width=w,xy=g,angle=t,
                                released=paid,held=50-len(paid),free_upper=goal-1,
                                upper=50-len(paid)+goal-1,stats=stats))
    return out

result=dict(pins=pins,gate=gate,relaxed='7.707108',branches=guards(),
            controls={name:control(name,op) for name,op in [('same',False),('opposite',True)]})
out=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
print(sha(out))

