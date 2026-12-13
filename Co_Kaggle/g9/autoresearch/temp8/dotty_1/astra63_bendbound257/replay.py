"""n257: bent arm capacity proof. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib

from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here))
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


import math
def fixture():
     X,Y=1.,-1.6;h=8.26526
     c,s=.8,.6;c2=5/math.sqrt(41);s2=4/math.sqrt(41)
     left=(X-.3*s,Y+.3*c)
     p=[(X+c*(i+.5)-s*(j+.5),Y+s*(i+.5)+c*(j+.5),math.atan(.75))for i in range(9)for j in range(5)]
     p+=[(left[0]-s2*(i+.5)-c2*(j+.5),left[1]-c2*(i+.5)+s2*(j+.5),-math.atan(.8))for i in range(8)for j in range(5)]
     def ok(x,y):
        for u,v,a in p:
           dx=x-u;dy=y-v
           c=math.cos(a);s=math.sin(a)
           if max(abs(dx),abs(dy),abs(c*dx+s*dy),abs(c*dy-s*dx))<(1+c+abs(s))/2-1e-10:return False
        return True
     for rank in range(16):
        for i in range(rank+1):
         j=rank-i
         for a,b in [(1,-1),(-1,1),(1,1),(-1,-1)]:
            x=a*(h-.5-i);y=b*(h-.5-j)
            if ok(x,y):p.append((x,y,0.))
     return [(repr(x*1.0000002),repr(y*1.0000002),repr(a))for x,y,a in p]

M=10**6
def measure(rows,bent):
    # Prove Hausdorff chart membership for the first 85 arms. 
    def inv(q):
        a=math.isqrt(K*K//q);return I(a,a+1)
    if bent:
        X,Y,delta=pt('1'),pt('-1.6'),pt('.3')
        c,s=pt('.8'),pt('.6');cb=5*inv(41);sb=4*inv(41)
        indices=list(range(85))
    else:
        X,Y,delta=pt('1.664214'),pt('-1.871320'),pt(0)
        c=s=cb=sb=inv(2)
        indices=list(range(172,257))
    for k,j in enumerate(indices):
        x,y,a=map(rat,rows[j])
        i,l=divmod(k,5)
        if i<9:
            p=pt(i if bent else 8-i)+pt('.5');q=pt(l)+pt('.5')
            u,v=X+c*p-s*q,Y+s*p+c*q
            c0,s0=c,s
        else:
            p=pt(i-9)+pt('.5');q=pt(l)+pt('.5')
            u,v=X-delta*s-sb*p-cb*q,Y+delta*c-cb*p+sb*q
            c0,s0=cb,-sb
            if not bent:a=a-pi2
        assert sm(abs(x-u),'.000025') and sm(abs(y-v),'.000025'),(j,x,y,u,v)
        ca,sa=cs(a)
        assert sm(abs(ca-c0),'.000005') and sm(abs(sa-s0),'.000005')
    for j,row in enumerate(rows):
        if j not in indices:assert sm(abs(rat(row[2])),'.00009')
    assert sm(2*H(pt('.00009'))*pt('.9999'),1)
    assert 25*10+30*8<500 # sqrt(.5)<.8
def controls():
    with open('submissions/submission_13.csv')as f:
        source=[r for r in csv.DictReader(f)if r['n']=='257']
    assert [int(r['square_id'])for r in source]==list(range(257))
    donor=[tuple(r[k]for k in ('x','y','angle'))for r in source]
    bent=fixture()
    assert len(bent)==232
    measure(donor,False);measure(bent,True)
    p=physical(donor,'16.535534')
    q=physical(bent,'16.530533905932784')
    return {'donor':p,'elbow':q}

def proj(m,r,n,t,X,Y,ta,tb,d,W=16530534):
   # Integer probe lower closure for exact tan, Q and slide, same method as C++.
   import math
   M=10**6;Z=999800;P=999790;H=W//2
   def cs(t):
      e=math.isqrt(M*M+t*t)+1
      return M*M//e,t*M//e
   c,s=cs(ta)
   lx=X-((s+2)*d+M-1)//M;hx=X-s*d//M
   ly=Y+c*d//M;hy=Y+((c+2)*d+M-1)//M
   def cut(m,r,x,X,y,Y,v,k,h):
      c,s=cs(v);g=c+s*v//M
      if not k:
         l=Y+max(-((h-X)*M//v),-((x-h)*v//M))
         u=y+min((x-h+m*g)*M//v,(h-X)*v//M+r*g)
      else:
         l=X+max(-((h-Y)*v//M),-((Y-h+r*g)*M//v))
         u=x+min((y-h)*v//M+m*g,(h-y)*M//v)
      return (max(-H,l),min(H,u))
   powers=[]
   for k in [0,1]:
      phases=[]
      hi=230400 if W>16530534 else 232900
      for off in [hi,-hi,0,100000,-100000]:
        levels=[];tot=pool=0
        for j in range(16):
            h=(2*j-15)*P//2+off
            assert -H+Z>h if j==0 else H-Z<h if j==15 else True
            a=cut(m,r,X,X,Y,Y,ta,k,h)
            b,c=cut(n,t,-hy,-ly,-hx,-lx,tb,1-k,-h)
            gaps=[];p=-H
            for l,u in sorted((a,(-c,-b))):
                if l<u:
                    if l>p:gaps.append((p,l))
                    p=max(p,u)
            if p<H:gaps.append((p,H))
            pool+=sum(q-p for p,q in gaps)//Z
            for p,q in gaps:
                if q-p>=Z:
                    levels.append((h,p,q,(q-p)//Z));tot+=(q-p)//Z
        phases.append((tot,pool,levels))
      powers.append(phases)
   return powers
def coupled(A,B):
   # Each gap has floor capacity. A shared marker has capacity one.
   from collections import deque
   n=len(A)+len(B)+2;S=n-2;T=n-1
   G=[{}for _ in range(n)]
   def add(i,j,r):G[i][j]=r;G[j][i]=0
   for i,x in enumerate(A):
      add(S,i,x[3])
      for j,y in enumerate(B):
        if x[1]<y[0]<x[2] and y[1]<x[0]<y[2]:add(i,j+len(A),1)
   for j,y in enumerate(B):add(j+len(A),T,y[3])
   ans=0
   while True:
      a={S:None};Q=deque([S])
      while Q and T not in a:
        i=Q.popleft()
        for j,r in G[i].items():
            if r and j not in a:a[j]=i;Q.append(j)
      if T not in a:
        # Residual reachable set explicitly exhibits the upper cut.
        upper=sum(x[3]for i,x in enumerate(A)if i not in a)
        upper+=sum(y[3]for j,y in enumerate(B)if j+len(A) in a)
        upper+=sum(1 for i,x in enumerate(A)for j,y in enumerate(B)if i in a and j+len(A) not in a
                   and x[1]<y[0]<x[2] and y[1]<x[0]<y[2])
        assert upper==ans
        return upper
      i=T;ans+=1
      while i!=S:
        j=a[i];G[j][i]-=1;G[i][j]+=1;i=j
def compare(z):
   A,B=z
   return [[t[0]for t in V]for V in z],[[t[1]for t in V]for V in z],[[coupled(a[2],b[2])for b in B]for a in A]

def calibrate():
    charts={}
    for name,args,goal in [
      ('source',(1664214,-1871320,1000000,1000000,0,16535534),[257,257,257]),
      ('narrow_same_register',(1664214,-1871320,1000000,1000000,0,16530534),[257,245,233]),
      ('bent',(1000000,-1600000,750000,800000,300000,16530534),[256,246,240])]:
        floors,pool,cuts=compare(proj(9,5,8,5,*args))
        assert [85+min(map(min,r))for r in [pool,floors,cuts]]==goal
        charts[name]=dict(args=args,totals=goal,pool=pool,floors=floors,joint=cuts)
    return charts
def sweep():
    import tempfile,subprocess
    cases=[(9,5,8,5,251,500000,5000000),
           (9,4,8,6,250,500000,4000000),
           (9,5,7,6,252,500000,5000000),
           (9,5,8,5,254,250000,5000000),
           (9,4,8,6,254,250000,4000000),
           (9,5,7,6,254,250000,5000000)]
    with tempfile.TemporaryDirectory()as d:
        exe=Path(d)/'bend'
        subprocess.run(['g++','-std=c++17','-O3',str(here/'bend.cpp'),'-o',str(exe)],check=True)
        s=subprocess.run([str(exe)],input=''.join(' '.join(map(str,c))+'\n'for c in cases),text=True,stdout=subprocess.PIPE,check=True)
    stats=[]
    rows=s.stdout.splitlines()
    assert len(rows)==len(cases)
    for case,row in zip(cases,rows):
        v=list(map(int,row.split()))
        assert tuple(v[:7])==case and len(v)==22
        nodes,walls,depth,maxcap,inconclusive=v[7:12]
        assert not inconclusive and maxcap<=case[4]
        assert nodes==2*(walls+sum(v[12:]))-1
        stats.append(dict(dimensions=case[:4],lower_t=case[5],max_slide=case[6],cap=maxcap,
            boxes=nodes,walls=walls,depth=depth,proof_leaves_x=v[12:17],proof_leaves_y=v[17:22]))
    return stats
if __name__=='__main__':
    data=dict(controls=controls(),calibration=calibrate(),sweep=sweep(),interval_scale=K,grid_scale=M,pins=pins)
    out=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
    out.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print(sha(out));print(data['sweep'])
