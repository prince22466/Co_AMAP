"""Guarded capacities for the n86 -> n87 shared key. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,tempfile,subprocess,csv,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here))
from verifier import Q,table,paid,K,cs,rat,pt,F,pi2,H,sm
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
    'dotty_1/astra63_joint87/receipt.json':'83ac3557f40fce1b5624a7759175bc49fee1f4135a44677c1bf56d354bccda0c',
    'dotty_1/astra63_joint87/key/assembly_74_9.83382.csv':'99cfef5bc5bc81ef0cae164cf78916e8b05fbf0983698ea7cd5366cff2303a8f',
    'dotty_1/astra63_joint87/left_only/assembly_81_9.83382.csv':'109d03ee55228c5ba2de59a3979c4d35ecedb0da33834b17ab5f5719d00944b8',
    'dotty_1/astra63_joint87/right_only/assembly_79_9.83382.csv':'11053cb676421da445c54033d435c6adbe06ab831ee08be6e92923cfd3190a93',
    'dotty_1/astra63_joint87/joint/assembly_84_9.83382.csv':'dfb87f7edb255afd38e15d29191d584720c1583b5e20db123dd44e3aa2dabfac'}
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




case=json.loads((here.parent/'astra63_joint87'/'receipt.json').read_text(),parse_float=str)
assert case['released']==paid and case['held']==74
def seats(name):
    if name=='key':return []
    return [tuple(map(rat,t))for t in case['generated'][name]['nominal_seats']]
def distance(A,B):
    x,y,a=A;u,v,b=B
    c,s=cs(a);e,f=cs(b);X=x-u;Y=y-v
    P=[abs(X*c+Y*s),abs(X*s-Y*c),abs(X*e+Y*f),abs(X*f-Y*e)]
    R=(1+abs(c*e+s*f)+abs(c*f-s*e))/2
    return max(a.l for a in P)-R.h,max(a.h for a in P)-R.l

gate='9.8338152699482707'
def physical(name,n):
    path=next(k for k in pins if 'assembly_%s_'%n in k)
    with locate(path).open()as f:
        rows=[tuple(r[h]for h in ('x','y','angle'))for r in csv.DictReader(f)]
    assert len(rows)==n
    data=[tuple(map(rat,p))for p in rows]
    W=pt(gate);wall=gap=10*K
    for i,(x,y,a)in enumerate(data):
        h=H(a)
        wall=min(wall,(x-h).l,(y-h).l,(W-x-h).l,(W-y-h).l)
        for e in data[:i]: gap=min(gap,distance((x,y,a),e)[0])
    assert min(wall,gap)>K//10**7
    held=[Q[j]for j in range(87)if j not in paid]+seats(name)
    assert len(held)==n
    match=[];cost=0
    for p in held:
        d=[max(abs(u-v).h for u,v in zip(P,p))for P in data]
        near=[i for i,t in enumerate(d)if t<K//100000]
        assert len(near)==1 and near[0]not in match
        match.append(near[0]);cost=max(cost,d[near[0]])
    routes=audit(rows)
    assert all(v['why']=='ok'and F(v['side'])<F(gate)for v in routes.values())
    return dict(n=n,v20=routes,min_raw_gap=gap,wall=wall,scale=K,pairs=n*(n-1)//2,max_registration_error=cost)

def cross():
    L=seats('left_only');R=seats('right_only')
    assert all(x.h<y.l for x,y,_ in L)and all(x.l>y.h for x,y,_ in R)
    overlaps=[]
    for i,A in enumerate(L):
        for j,B in enumerate(R):
            l,h=distance(A,B)
            if h<0:overlaps.append([i,j,h])
            else:assert l>=0
    assert len(overlaps)==5
    movement=[]
    for i,j,t in [(1,2,'.42821'),(4,4,'.47918')]:
        u,v=[L[i][k]-R[j][k]for k in range(2)]
        d2=u*u+v*v
        assert F(d2.h,K)<(1-2*F(t))**2
        movement.append(dict(L=i,R=j,dist_sq_hi=d2.h,one_move_gt=t))
    key_overlap=[j for j in range(86)if distance(Q[j],Q[86])[1]<-K//10000000]
    assert key_overlap==[21,74]
    assert all(max(map(abs,distance(Q[j],Q[86])))<K//10**7 for j in [16,20])
    return dict(scale=K,nominal_cross_gap_upper=overlaps,movement=movement,key_severe_overlap=key_overlap,key_neighbors=[16,20])

markers=json.loads((here/'markers.json').read_text())
def run(exe,side,which=None,region=0,guard=2500):
    data=markers[side]
    w=data['width'];price=data['markers']
    assert 0<w<=100000 and all(0<=x<=7500000 and 0<=y<=7500000 and 0<z<2**31 for x,y,z in price)
    menu=side=='weights'
    del Q[87:]
    if not menu:
        points=seats(side+'_only')
        if which is not None:points=[points[k]for k in which]
        Q.extend(points)
    raw=f'{w} {6 if menu else 64} {region} {len(price)}\n'+table(guard=guard,menu=menu)+'\n'.join(' '.join(map(str,row))for row in price)+'\n'
    s=subprocess.run([exe],input=raw,capture_output=True,text=True,check=True)
    cells,poses,total,minimum,cap=map(int,s.stdout.splitlines()[0].split())
    assert total==sum(z for x,y,z in price)<10**12 and poses>0
    assert cap==(total//minimum if minimum else -1)
    print(side,which,region,guard,s.stdout.splitlines()[0],flush=True)
    return dict(side=side,selected=which,sector=region,held_xy_rad_micros=guard,held_count=len(Q)-len(paid),markers=len(price),
                nodes=cells,leaf_angle_boxes=poses,total_mass=total,min_price=minimum,upper=cap if minimum else None)

result=dict(pins=pins,material=gate,wall_relaxation='9.833820',marker_sha256=sha(here/'markers.json'),cross=cross(),
            controls={name:physical(name,n)for name,n in [('key',74),('left_only',81),('right_only',79),('joint',84)]})
with tempfile.TemporaryDirectory()as tmp:
    exe=Path(tmp)/'verify'
    subprocess.run(['g++','-std=c++17','-O3',here/'verify.cpp','-o',exe],check=True)
    result['menu']=run(exe,'weights',guard=500)
    assert result['menu']['upper']==12
    for side,cut,reg,cap in [('left',[1,4],1,3),('right',[2,4],-1,5)]:
        whole=run(exe,side)
        pair=run(exe,side,cut,reg)
        individual=[run(exe,side,[i],reg)for i in cut]
        assert whole['upper']==pair['upper']==cap and whole['held_count']+cap==84
        assert all(t['upper']is None for t in individual)
        result[side]=dict(whole=whole,pair=pair,one_pin_ablation=individual)
out=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
print(sha(out))

