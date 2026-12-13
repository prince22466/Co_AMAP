"""Two guarded capacities for the n106 -> n107 mirror exchange. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,tempfile,subprocess,csv,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here))
from geometry import Q,table,rhs,old,left,right,K,cs,rat,pt,F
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
    'dotty_1/astra63_return107/open103/assembly_103_10.84167.csv':'68ff793dab7afec4211572562d4cb7fcfb276da9fd2440f2f92ab0af42029dd6',
    'dotty_1/astra63_return107/paired/assembly_105_10.84167.csv':'fcb3ae327eabb7e0ac85bddb6534f70e9fdb449bca2da1c6cb12f85d05cf345c'}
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



def physical(n):
    path=next(k for k in pins if 'assembly_%s_'%n in k)
    with locate(path).open()as f:
        rows=[tuple(r[h]for h in ('x','y','angle'))for r in csv.DictReader(f)]
    assert len(rows)==n
    data=[tuple(map(rat,p))for p in rows]
    W=pt('10.8416671928435')
    wall=gap=10*K
    for i,(x,y,a)in enumerate(data):
        c,s=cs(a);h=(c+abs(s))/2
        wall=min(wall,(x-h).l,(y-h).l,(W-x-h).l,(W-y-h).l)
        for u,v,b in data[:i]:
            e,f=cs(b);X=x-u;Y=y-v
            sep=max(abs(X*c+Y*s).l,abs(X*s-Y*c).l,abs(X*e+Y*f).l,abs(X*f-Y*e).l)
            R=(1+abs(c*e+s*f)+abs(c*f-s*e))/2
            gap=min(gap,sep-R.h)
    assert min(wall,gap)>K//10**7
    match={};cost=0
    for j in range(len(Q)):
        if j in old+rhs:continue
        d=[max(abs(u-v).h for u,v in zip(P,Q[j]))for P in data]
        near=[i for i,t in enumerate(d)if t<K//100000]
        assert len(near)==1 and near[0]not in match.values()
        match[j]=near[0];cost=max(cost,d[near[0]])
    assert len(match)==103
    routes=audit(rows)
    assert all(v['why']=='ok'and F(v['side'])<F('10.8416671928435')for v in routes.values())
    result=dict(n=n,v20=routes,min_raw_gap=gap,wall=wall,scale=K,pairs=n*(n-1)//2,registered=match,register_max_error=cost)
    for name,extra in [('fixed',[]),('joint',left+right)]:
        held={v for j,v in match.items()if j not in extra}
        cut=pt('6.66')
        occupants=[[i for i,(x,_,_)in enumerate(data) if i not in held and (x-cut).h<0],
                   [i for i,(x,_,_)in enumerate(data) if i not in held and (x-cut).l>0]]
        assert [len(z) for z in occupants]==[(n-len(held))//2]*2
        result[name]=occupants
    return result
def proof(exe,extra):
    data=table(extra,5000)
    p=subprocess.run([exe],input=data,capture_output=True,check=True,text=True)
    assert not p.stderr
    z={}
    for row in p.stdout.splitlines():
        key,*cols=row.split()
        z.setdefault(key,[]).append([int(k)for k in cols if k.lstrip('-').isdigit()])
    n=103-len(extra)
    h,nn,held=z['cells'][0]
    assert held==n
    assert sum(v[1] for v in z['pod'])==nn
    assert z['joint'][0][0]==6660000
    cap=[4,4,7]if extra else [1,1,2]
    assert [r[2]for r in z['relaxed']]==cap
    assert [r[1]for r in z['excluded']]==[k+1 for k in cap]
    if not extra:
        assert max(v[-1] for v in z['pod'])<10**12
    else:
        _,ok,all_=z['joint'][0]
        assert 0<ok<all_ and sum(cap[:2])>cap[-1]
    result=dict(input_hash=hashlib.sha256(data.encode()).hexdigest(),
                output_hash=hashlib.sha256(p.stdout.encode()).hexdigest(),
                held=held,free_attempt=107-held,total_upper=held+cap[-1],
                side_caps=cap[:2],joint_cap=cap[-1],trace=z)
    print(p.stdout,flush=True)
    return result
def main(out):
    out.mkdir(exist_ok=True,parents=True)
    src={k:sha(here/k)for k in ['check.cpp','geometry.py','replay.py']}
    data=dict(input_pins=pins,sources=src,wall_relax='10.841670',nominal='10.841661',
              guard='0.005',deleted_donor=old,B=rhs,switch=left+right,marker='6.66',
              control103=physical(103),control105=physical(105))
    with tempfile.TemporaryDirectory(dir=out)as tmp:
        exe=Path(tmp)/'check'
        subprocess.run(['g++','-std=c++17','-O3',str(here/'check.cpp'),'-o',str(exe)],check=True)
        data['fixed']=proof(exe,[])
        data['joint']=proof(exe,left+right)
    p=out/'proof.json';p.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print(sha(p))
if __name__=='__main__':main(Path(sys.argv[1])if len(sys.argv)>1 else here)

