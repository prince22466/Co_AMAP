"""n207: all angles for the four tips and five shoulders. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,tempfile,subprocess,csv,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here))
from verifier import D,T,S,poses,table,K,I,cs,rat,pt,F,pi2,H,sm,scalar,step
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
    'dotty_1/astra63_asym207/balanced/assembly_206_14.87596.csv':'a72a8d710de7eed566f8cba06afe1221c0fc145bb1b4b5648b6a33878f715ab1',
    'dotty_1/astra63_asym207/asymmetric/assembly_206_14.87596.csv':'8db83205fbab5175cf157468b231a0e16dd29520bcdb6c3e0c81dc2bc216425f'}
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


gate='14.875960371555593'
def physical(rows):
    n=len(rows)
    data=[tuple(map(rat,p))for p in rows]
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

# Virtual protected corner: exact bounds used in README.
def corners():
    eta=pt('.0008');hi=pt('.497');lo=pt('.123');d=pt('.45002')
    assert sm(pi2/128,'.012272') and sm(pi2/2,'.786')
    assert sm('.4992',pt('.5')/pt('1.0005')-pt('.00052'))
    assert sm(2*pt('.35355')*pt('.35355'),'.25')
    assert sm('.852',pt('.4992')+pt('.35355'))
    assert sm(d*d+pt('.148')*pt('.148'),pt('.498')*pt('.498'))
    assert sm('.498',pt('.5')-2*eta)
    assert sm('.45002',pt('.5')-2*eta)
    assert sm(4*eta,'.004')
    assert sm(2*(d-lo)*(d-lo),'.25')
    assert sm(hi+pt('2.5')*eta,'.5')
    plus=minus=0;n=0
    for t in step('0','.786','.0005'):
        c,s=cs(t)
        z=(c+s-1)/2
        upper=c*(hi-z+eta)+s*(d-lo+3*eta)
        lower=s*(hi-(1-c)/(2*c)+2*eta)+c*(d-lo)
        plus=max(plus,upper.h);minus=max(minus,lower.h);n+=1
    assert max(plus,minus)<K//2
    return dict(cells=n,upper_m=plus,upper_minus_m=minus,scale=K,step_rad='.0005',post_half='.4992',lo='.123',hi='.497')

stops={44:[35,195],104:[202,95],120:[119,112],128:[112,58],201:[195,202]}
def run(exe,name):
    f=next(k for k in pins if '/'+name+'/' in k)
    with locate(f).open()as w:
        rows=[tuple(p[h]for h in ('x','y','angle'))for p in csv.DictReader(w)]
    Q=poses(name)
    assert len(rows)==206 and len(Q)==207 and sorted(stops)==S+[201]
    for j,(u,v)in stops.items():
        sign=1 if j in (44,104,201)else -1
        x,y,a=Q[j]
        assert a.l==a.h==0
        for k,r,s in [(u,x-sign,y),(v,x,y+sign)]:
            assert k not in S+T+[201]
            X,Y,A=Q[k]
            assert A.l==A.h==0 and sm(abs(X-r),'.00002') and sm(abs(Y-s),'.00002')
    original=physical(rows)
    assert original['negative_positive']==([18,20]if name=='asymmetric'else[19,19])
    # Pay full #201. No other change, remove precisely its two collisions.
    added=('5.5000021','9.3759558751906','0')
    P=tuple(map(rat,added))
    hits={i:distance(P,Q[i])[1]for i in range(207)if i!=201 and distance(P,Q[i])[1]<0}
    assert sorted(hits)==[52,113]
    rows.insert(201,added)
    paid=physical([r for j,r in enumerate(rows)if j not in hits])
    assert paid['n']==205 and paid['upright']==169
    raw='250000 4 '+table(Q,T,guard=500)
    out=subprocess.run([exe],input=raw,capture_output=True,text=True,check=True)
    words=out.stdout.split()
    assert len(words)==10 and words[::2]==['cells','nodes','complete','refined','unresolved']
    stats=dict(zip(words[::2],map(int,words[1::2])))
    assert stats['unresolved']==0 and stats['complete']>0
    print(name,stats,flush=True)
    return dict(original=original,paid_201=paid,collision_gap_upper=hits,added_row=added,proof=stats,
                geometry_sha256=hashlib.sha256(raw.encode()).hexdigest())

result=dict(pins=pins,material=gate,wall_relaxation='14.875961',tips=T,shoulders=stops,held=198,
            held_xy_rad='.0005',shoulder_xy='.45002',angles='free on 4 tips + 5 shoulders',corner=corners(),
            paid_min=205,paid_max=206)
with tempfile.TemporaryDirectory()as tmp:
    exe=Path(tmp)/'verify'
    subprocess.run(['g++','-std=c++17','-O3',here/'verify.cpp','-o',exe],check=True)
    for name in ('balanced','asymmetric'):
        result[name]=run(exe,name)
out=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
print(sha(out))

