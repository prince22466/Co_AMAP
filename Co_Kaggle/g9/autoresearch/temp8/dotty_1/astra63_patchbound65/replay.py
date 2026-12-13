"""n65: independently moving patches and marker phases. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib

from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here.parent/'astra63_recoverbound298'))
from verifier import K,cs,rat,pt,F,H,sm,I,big,pi2
assert __debug__
def sha(f):return hashlib.sha256((Path("submissions")/f if f=="submission_13.csv" else Path(f)).read_bytes()).hexdigest()
pins={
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
U=8.53050
T=math.atan2(.6,.8)
C='8.530534'
def rot(p,j):
    x,y,a=p
    for _ in range(j):x,y=-y,x
    return (x,y,a)
def frame(P):
    return [rot(p,j)for j in range(4)for p in P]
def core(ds,ts,signs=(1,1,1,1)):
    out=[(0,0,math.pi/4)]
    for j,(d,t) in enumerate(zip(ds,ts)):
        d*=signs[j]
        r=min(.8+math.sqrt(.5),(.5+.8*math.sqrt(.5)-.1*d)/.7)
        x,y=(r+d)/2,(r-d)/2
        for u,v in [(x,y),(x+.8-.6*t,y+.6+.8*t)]:
            out.append(rot((u,v,T) if signs[j]==1 else (v,u,-T),j))
    out.extend(frame([(U/2-.5-i,U/2-.5-j,0.)for i in range(3)for j in range(3-i)]))
    assert len(out)==33
    return out
def padded(P):
    return [(repr(1.0000003*x),repr(1.0000003*y),repr(a))for x,y,a in P]
def verify_scope(P):
    assert all(abs(q)<4 and abs(1.0000003*q-q)<.000002 for x,y,a in P for q in (x,y))
    assert all(a in [T,-T,0.,math.pi/4]for x,y,a in P)
    return physical(padded(P),C)
def calibration():
    seven=[(3.76525,.76525,0.),(3.76525,-.76525,0.)]+[(2.76525,j,0.)for j in [-1.76525,-.76525,.76525,1.76525]]+[(1.6,.15,T)]
    ds=[-.21,-.19,-.17,-.23];ts=[-.05,.08,.04,.12]
    balanced=core(ds,ts)+frame(seven)
    assert len(balanced)==61
    mixed=core([-.2,0,-.19,.01],[.02,-.015,.01,-.02],[1,-1,1,-1])+frame(seven[:6])
    mixed.extend([(1.54,.15,T),(0.,1.63,T),(-1.54,-.15,T),(0.,-1.63,T)])
    assert len(mixed)==61
    # All four local transfers can use this same octet if allowed to choose
    # the two boundary phases afresh. Keep both incoming and outgoing anchors.
    eight=[(2.758653593128807,.10737854249492366,T),(2.11,-.75,T),
        (1.9986535931288072,.7873785424949237,T),(1.2566875,.11,T),
        (3.76525,.76525,0.),(3.76525,-.6376741523516818,0.),
        (2.76525,1.76525,0.),(2.76525,-1.7585625,0.)]
    assert all(x>abs(y)for x,y,a in eight+seven)
    host=core([-.4,-.4,.15,.4],[0.]*4)
    copies=frame(eight)
    # The regulator below checks all 4 independently turned true local
    # certificates. Only the single shared host can be used in a real box.
    allarms=[verify_scope([rot(p,j) for p in host+eight])for j in range(4)]
    H=[tuple(map(rat,t))for t in padded(host)]
    S=[tuple(map(rat,t))for t in padded(copies)]
    clashes=[]
    for i,p in enumerate(H):
        for j,q in enumerate(S):
            lo,hi=distance(p,q)
            if hi<0:clashes.append([i,j//8,j%8,hi])
            else:assert lo>0
    assert len(clashes)==12 and {j for i,j,k,v in clashes}=={1,2,3}
    donor=[tuple(row[k] for k in ('x','y','angle'))for row in csv.DictReader(open('submissions/submission_13.csv'))if row['n']=='65']
    assert len(donor)==65
    return dict(opposite=verify_scope(mixed),balanced=verify_scope(balanced),balanced_offsets=[ds,ts],local=allarms,
         copied_32=verify_scope(copies),single_host=verify_scope(host),cross=clashes,
         donor=physical(donor,'8.535534'))
def sweep():
    f=here/'patch.cpp'
    with tempfile.TemporaryDirectory()as d:
        exe=Path(d)/'patch'
        subprocess.run(['g++','-std=c++17','-O3','-fsanitize=signed-integer-overflow','-fno-sanitize-recover=all',str(f),'-o',str(exe)],check=True)
        s=subprocess.run([str(exe)],check=True,capture_output=True,text=True)
    records=[list(map(int,t.split()))for t in s.stdout.splitlines()]
    assert len(records)==142
    assert records[-1][:6]==[1,1,8,-350000,350000,50000] and records[-1][7]==1
    assert not any(t[7]for t in records[:-1])
    R=range(-7,8,2)
    grade=lambda i:0 if i<=-3 else (1 if i<=1 else 2)
    phases=[[9,i,j,200000]for i in (-200000,200000)for j in (-200000,200000)]
    phases.extend([[8,i*50000,j*50000,50000]for i in R for j in R if grade(i)>=grade(j)])
    assert [t[:6]for t in records[:-1]]==[[p,q]+v for p,q in [(1,1),(1,-1),(-1,1)]for v in phases]
    assert all(grade(-i)==2-grade(i)for i in R)
    limit={(i,j):(8 if i<j else 7) for i in range(3) for j in range(3)}
    score=lambda v:33+sum(limit[v[i],v[i-1]]for i in range(4))
    total=collections.Counter(score(v)for v in itertools.product(range(3),repeat=4))
    assert max(total)==63 and min(total)==61
    return dict(cpp=sha(f),sweep=records,negative_nodes=sum(t[8]for t in records[:-1]),
                phase_caps=dict(sorted(total.items())),cap=63)
if __name__=='__main__':
    data=dict(geometry=calibration(),bounds=sweep(),pins=pins,seed=None)
    out=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
    out.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print(sha(out),'CPU',time.process_time()+resource.getrusage(-1).ru_utime+resource.getrusage(-1).ru_stime,'RSS KiB',max(resource.getrusage(0).ru_maxrss,resource.getrusage(-1).ru_maxrss))
    print(data['bounds']['negative_nodes'],data['bounds']['phase_caps'])

