"""n73: shared assignments at crossed ports. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib

from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here.parent/'astra63_recoverbound298'))
from verifier import K,cs,rat,pt,F,H,sm,I,big,pi2
assert __debug__
def locate(p):
    p=str(p)
    if p=='submission_13.csv':return Path('submissions')/p
    if p.startswith('dotty_1/'):return Path(__file__).resolve().parent.parent/p.removeprefix('dotty_1/')
    return Path(p)
def sha(p):return hashlib.sha256(locate(p).read_bytes()).hexdigest()
pins={
    'dotty_1/astra63_recoverbound298/verifier.py':'240edc7168aacb4705d88a492b9ff98f24a61375ad6426e11005fe8b3b9b8fde',
    'autoresearch/common/official_v20.ipynb':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
    'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
    'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
    'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',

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


import subprocess,tempfile
# Every holder of an axis-insquare marker has to pay for its center.
M=1000000;P=999800;Z=999900;HW=4497500
def own(k):
    x,y=P*(2*(k%8)-7)//2,P*(2*(k//8)-7)//2
    return (max(-HW+Z//2,x-Z//2),min(HW-Z//2,x+Z//2),max(-HW+Z//2,y-Z//2),min(HW-Z//2,y+Z//2))
def centercheck(cell,A,depth=0):
    x,X,y,Y=cell
    for a,b,c,d in A:
        u=max(0,X-a,b-x)-Z//2
        v=max(0,Y-c,d-y)-Z//2
        if max(0,u)**2+max(0,v)**2 < M*M//4: return 1
    if depth>=30:return -1
    m=x+(X-x)//2;n=y+(Y-y)//2
    pair=[(x,m,y,Y),(m,X,y,Y)]if X-x>Y-y else [(x,X,y,n),(x,X,n,Y)]
    l=centercheck(pair[0],A,depth+1)
    if l<0:return -1
    r=centercheck(pair[1],A,depth+1)
    return 1+l+r if r>=0 else -1

def grid(k):
    return tuple(rat(F(P*(2*j-7),2*M)) for j in (k%8,k//8))
def read(n):
    with open('submissions/submission_13.csv') as f:
        rows=[tuple(r[h] for h in ('x','y','angle')) for r in csv.DictReader(f) if r['n']==str(n)]
    assert len(rows)==n
    return rows
def pad(rows,scale=1.0000002,d=0.):
    return [tuple(map(repr,(float(x)*scale+d,float(y)*scale+d,(float(t)+math.pi/4)%(math.pi/2)-math.pi/4))) for x,y,t in rows]
def owners(rows):
    a=[tuple(map(rat,t)) for t in rows]
    ids=[]
    for k in range(64):
        u,v=grid(k)
        claimed=[]
        for i,(x,y,t) in enumerate(a):
            c,s=cs(t)
            p=abs(c*(u-x)+s*(v-y))
            q=abs(c*(v-y)-s*(u-x))
            if max(p.h,q.h)<K//2:claimed.append(i)
            else:assert max(p.l,q.l)>K//2
        assert len(claimed)==1
        ids.append(claimed[0])
    assert len(set(ids))==64
    return dict(marker_owner=ids,unmarked=sorted(set(range(len(a)))-set(ids)))
def control(rows):
    return physical(rows,'8.995')|owners(rows)

source=read(71)
base=pad(source)
check71=control(base)
ports=[51,70]
assert [check71['marker_owner'][k] for k in (12,33)]==ports
check70=[control(pad(read(70),d=d)) for d in (0.,.04)]
assert [t['unmarked'] for t in check70]==[[10,21,23,32,43,62],[10,13,23,32,43,62]]
free_pair=[34,15]
paid71=pad(source,1.002)
for i,s in zip(free_pair,['.0015','-.0015']):
    paid71[i]=(*paid71[i][:2],s)
check71b=control(paid71)
assert check71b['marker_owner']==check71['marker_owner']
assert all(abs(F(t))<=F('.0001') for i,(x,y,t) in enumerate(paid71[:48]) if i not in free_pair)
assert all(abs(F(paid71[i][k])-F(source[i][k]))<F('.12') for i in range(48,71) for k in range(2))
# Counterfactual: marker credits become 9, but actual collisions have to be charged.
decoy=base.copy()
for i,d in zip(ports,[.095,-.095]):
    x,y,a=decoy[i]
    decoy[i]=(repr(float(x)+d),repr(float(y)-d),a)
decoy.extend([('.01','-2.04','0'),('-2.04','.01','0')])
debt=owners(decoy)
assert [debt['marker_owner'][k] for k in (12,33)]==[71,72]
a=[tuple(map(rat,t)) for t in decoy]
conflicts=[]
for i in range(73):
    for j in range(i):
        lo,hi=distance(a[i],a[j])
        assert hi<0 or lo>0
        if hi<0:conflicts.append((j,i))
keep={51,70,71,72}
assert all(len(keep.intersection(edge))==1 for edge in conflicts)
deleted=sorted(set(itertools.chain(*conflicts))-keep)
residual=physical([t for i,t in enumerate(decoy) if i not in deleted],'8.995')
assert len(conflicts)==len(deleted)==12 and residual['n']==61
debt.update(conflicts=conflicts,required_deletions_if_keeping_ports=deleted,paid_witness=residual)

def windows(d):
    result=[]
    for x,y,_ in source[48:]:
        def guard(q):return [math.floor((F(q)-d)*M)-1, math.ceil((F(q)+d)*M)+1]
        result.append([*guard(x),*guard(y)])
    return result
blocked=[k for k,i in enumerate(check71['marker_owner']) if i>=48]
available=[k for k in range(64) if k not in blocked]
assert len(available)==48
# Route each calibrated paid axis through the same insquare-marker assignment.
for rows,charged in [(base,set(range(48))),(paid71,set(range(48))-set(free_pair))]:
    for k in available:
        i=check71['marker_owner'][k]
        if i not in charged:continue
        x,y,t=map(F,rows[i])
        assert abs(t)<=F('.0001')
        p,q=grid(k)
        assert abs(rat(x)-p).h*2*M<Z*K and abs(rat(y)-q).h*2*M<Z*K
blocked_nodes={k:centercheck(own(k),windows(F('.20'))) for k in blocked}
assert min(blocked_nodes.values())>0
def ang():
    for i in range(-16,16):
        for v in cs(pi2*i/32):
            a=v.l*M//K
            assert -((-v.h*M)//K)-a<=2
            yield a
def case(exe,d,drop,goal,sample=False):
    a=windows(F(d)); aa=list(ang())
    samples=sorted(available.index(check71['marker_owner'].index(i)) for i in free_pair) if sample else [-1,-1]
    command=aa+[23,48,drop,goal,220000,4000]+samples+list(itertools.chain(*a))+available
    nums=list(map(int,subprocess.check_output([exe],input=(' '.join(map(str,command))+'\n').encode()).split()))
    keys='patterns open propagation_pops center_nodes combination_tries pre_spin_tuples enough_coarse_cells patterns_with_pre_spin_tuple spin_prunes propagation_limits'.split()
    assert len(nums)==len(keys)
    r=dict(zip(keys,nums))
    if sample:assert r['patterns']==r['open']==1
    else:assert r['patterns']==math.comb(48,drop) and r['open']==0
    return dict(guard=d,near_axes=48-drop,free=goal-71+drop,goal=goal,omitted_markers=[available[i] for i in samples] if sample else 'any',**r)
with tempfile.TemporaryDirectory() as td:
    exe=Path(td)/'proof'
    subprocess.run(['g++','-std=c++17','-O3','-fsanitize=signed-integer-overflow','-fno-sanitize-recover=all',here/'cross.cpp','-o',exe],check=True)
    paired_test=case(exe,'.12',2,71,True)
    cases=[case(exe,d,k,g) for d,k,g in [('.20',0,72),('.20',1,73),('.12',1,72),('.12',2,73)]]
out=dict(source=pins,seed='deterministic; no RNG',width='8.995',geometry_gap_units='1e-24',calibrations=dict(source71=check71,off_axis_pair71=check71b,related70=check70),
         double_port_decoy=debt,blocked_marker_nodes=blocked_nodes,free_pair71_test=paired_test,cases=cases)
path=Path(sys.argv[1]) if len(sys.argv)>1 else here/'proof.json'
path.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
print(json.dumps(cases,indent=2));print(sha(path))
u=resource.getrusage(-1)
print('CPU',time.process_time()+u.ru_utime+u.ru_stime,'max individual RSS KiB',max(resource.getrusage(0).ru_maxrss,u.ru_maxrss))

