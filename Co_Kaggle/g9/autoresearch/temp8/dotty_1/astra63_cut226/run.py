"""226: row transposition. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control

W=15.530533905932752
L=15.563625652325179
source_csv=next(p for p in (Path('submission_13.csv'),Path('submissions/submission_13.csv')) if p.is_file())
def sha(path):return hashlib.sha256((source_csv if str(path)=='submission_13.csv' else Path(path)).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
def donor(n):
    assert n==227
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(source_csv.open()) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(227)
C=W-7e-6
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))




axis=np.flatnonzero(abs(q[:,2])<1e-8)
tilt=np.flatnonzero(abs(q[:,2])>=1e-8)
def remount(w=C,delete=211):
 x=q.copy()
 f=np.abs(q[axis,:2]-.5-np.rint(q[axis,:2]-.5))>.2
 x[axis,:2]=q[axis,:2]+(w-L)*f
 x[axis,2]=0
 ids=axis[axis!=delete]
 return x[ids],ids

t=-q[167,2];c=np.cos(t);s=np.sin(t);h=(c+s)/2
e=np.array([c,-s]);f=np.array([s,c]);R=np.column_stack([e,f]);v=2-h-1/(c+s)
def pair(w=C,bill='cut'):
 H,ids=remount(w,delete=211 if bill in ['cut','erase'] else 57)
 x=q.copy();x[ids]=H
 if bill=='cut':
    x[201]=[5+h,w-7+v,-t]
    x[202]=[5+2-v,w-7+2-h,-t]
 return x,ids


A=np.array([[78,73,66],[79,80,74],[84,85,81],[187,177,167],[188,178,168],[189,179,169],[200,190,180],[191,181,171],[192,182,172],[193,183,173],[204,194,184],[195,185,175],[196,186,176],[45,49,48],[38,44,43],[37,36,42]])


def initial(w=C):
 X=q[tilt].copy()
 X[:,:2]+=e*(w-L)*c
 X[:,2]=-t
 return X[:,:2]@R
def ranges(w,H,u,r=0):
 v1=max((h-u*c)/s,(h+u*s)/c)
 v2=min((w-h-u*c)/s,(w-h+u*s)/c)
 intervals=[(v1,v2)]
 for x,y,a in H:
    z=np.array([x,y])@R;d=u-z[0]
    close=abs(a)<.01;g=.5+h if close else 1.
    if abs(d)>=g-1e-10:continue
    lo=-g;hi=g
    if close:
       lo=max(lo,(-g-c*d)/s,(-g+s*d)/c)
       hi=min(hi,( g-c*d)/s,( g+s*d)/c)
    l=z[1]+lo;m=z[1]+hi
    if m-l<=1e-10:continue
    J=[]
    for p,q1 in intervals:
       if p<=l+1e-10:J.append((p,min(q1,l)))
       if m<=q1+1e-10:J.append((max(m,p),q1))
    intervals=J
 return [(a,b)for a,b in intervals if a<b+1e-10]


def dagsolve(w,x,ids,RAD):
    H=x[ids]
    UV=initial(w)
    order=np.argsort(UV[:,1]);uv=UV[order]
    idx=tilt[order]
    domain=[[(max(l,v-RAD),min(m,v+RAD))for l,m in ranges(w,H,u) if max(l,v-RAD)<min(m,v+RAD)+1e-10]for u,v in uv]
    adj=[np.flatnonzero(abs(u-uv[:a,0])<1.-1.e-10).tolist()for a,(u,vv)in enumerate(uv)]
    n=len(uv)
    def trial(active):
      W=np.full(n,-100.)
      prev=[0]*n
      failures=[]
      for i in range(n):
        if not active>>i&1:continue
        crest=-100.;m=-1
        for j in adj[i]:
          if W[j]+1>crest:crest=W[j]+1;m=j
        for di,(a,b) in enumerate(domain[i]):
          if crest<=b+1.e-10:
             W[i]=max(crest,a)
             prev[i]=(1<<i)|(0 if m<0 or (di==0 and a>=crest-1.e-10) else prev[m]);break
        else:
          failures.append((1<<i)|(0 if m<0 or not domain[i] else prev[m]))
      return W,failures

    full=(1<<n)-1
    cache={}; calls=0
    def viol(active):
       nonlocal calls
       if active not in cache:
          cache[active]=trial(active)[1];calls+=1
       return cache[active]
    def mincover(clauses):
       memo={}
       def rec(q):
          if q not in memo:
            if not q:return 0
            branch=min(q,key=lambda m:m.bit_count());best=full
            while branch:
              b=branch&-branch;branch^=b
              r=b|rec(tuple(x for x in q if not x&b))
              if r.bit_count()<best.bit_count():best=r
            memo[q]=best
          return memo[q]
       return rec(clauses)
    clauses=()
    for _ in range(500):
       dead=mincover(clauses)
       active=full^dead
       cuts=viol(active)
       if not cuts:break
       for f in cuts:
          for i in range(n):
             if f>>i&1 and viol(f^(1<<i)): f^=1<<i
          assert f
          clauses+=(f,)
    else:raise ValueError(len(clauses))
    best=active;nodes=calls
    W,fail=trial(best)
    keep=np.where(W>-10.)[0]
    Z=np.c_[np.c_[uv[keep,0],W[keep]]@R.T,np.full(len(keep),-t)]
    Y=np.vstack([H,Z])
    assert np.min(sat(Y,Y)+np.eye(len(Y))*10)>-1.e-9
    return Y,idx[keep],nodes,[[int(idx[i])for i in range(n)if f>>i&1]for f in clauses]


B=10**9
def rnd(a):return int(round(float(a)*B))
def floor(a,b):return a//b
def ceil(a,b):return -((-a)//b)
def relax(H,w,radius=50000,RAD=32.):
 # loss on normalized SAT projection 5d + 2e−7 (includes coordinate rounding)
 Cc,Ss=rnd(c),rnd(s)
 Hh=rnd(h)
 eps=5*radius+200
 M=rnd(w)+1
 def dom(u0,v0):
    hq=Hh-eps
    lo=max(floor(hq*B-Cc*u0,Ss),floor(hq*B+Ss*u0,Cc),v0-rnd(RAD)-20)
    hi=min(ceil((M-hq)*B-Cc*u0,Ss),ceil((M-hq)*B+Ss*u0,Cc),v0+rnd(RAD)+20)
    intervals=[(lo,hi)] if lo<=hi else []
    for x,y,a in H:
       j,k=rnd(x*c-y*s),rnd(x*s+y*c)
       d=u0-j
       g=(B//2+Hh if abs(a)<.01 else B)-eps
       if abs(d)>=g:continue
       lo=-g;hi=g
       if abs(a)<.01:
          lo=max(lo,ceil(-g*B-Cc*d,Ss),ceil(-g*B+Ss*d,Cc))
          hi=min(hi,floor(g*B-Cc*d,Ss),floor(g*B+Ss*d,Cc))
       lo+=k;hi+=k
       if hi<=lo:continue
       intervals=[pair for p,q1 in intervals for pair in [(p,min(q1,lo)),(max(p,hi),q1)]if pair[0]<=pair[1]]
    return intervals
 U={int(k):(rnd(u),rnd(v0)) for k,(u,v0) in zip(tilt,initial())}
 D={k:dom(*a)for k,a in U.items()}
 def impossible(keys):
    pos={}
    for i in keys:
       v=max((p+B-eps for j,p in pos.items()if abs(U[j][0]-U[i][0])<B-eps),default=0)
       for l,r in D[i]:
          if v<=r:pos[i]=max(v,l);break
       else:return True
    return False
 return impossible
def reduced(cuts):
   from functools import lru_cache
   @lru_cache(None)
   def solve(C):
      if not C:return 0
      return 1+min(solve(tuple(x for x in C if i not in x))for i in min(C,key=len))
   return solve(tuple(tuple(x)for x in cuts))

def audit(out,X,W=W,C=C):
    # Positive margins while preserving side-one squares.
    Z=np.c_[X[:,:2]*(1+2.e-7)+1.e-6,X[:,2]]
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(X,X,i,j)
    p=sat_pairs(Z,Z,i,j);V=verts(Z);wall=np.minimum(V,W-V).min()
    assert np.minimum(verts(X),C-verts(X)).min()>-1e-10 and raw.min()>-1e-10 and p.min()>1.9e-7 and wall>2.e-7
    rec=audit_control(out,Z,W)
    assert rec['n']==len(Z) and len(rec['routes'])==4 and rec['side']<W
    return dict(n=len(Z),upright=int((abs(Z[:,2])<1e-8).sum()),pairs=len(i),
        nominal_min=raw.min(),min_sat=p.min(),min_wall=wall,
        v20=rec,sha256=sha(out/rec['file']))


root=Path(__file__).parent


import resource
def details(X):
   pairs=[(210,201),(201,202),(202,213),(201,191),(202,192),(193,203),(203,204),(184,174)]
   out={}
   for i,j in pairs:
      d=X[j,:2]-X[i,:2]
      r=.5+h if abs(X[i,2]-X[j,2])>.01 else 1.
      out[str(i)+'-'+str(j)]=dict(delta=d.tolist(),sat=sat(X[i:i+1],X[j:j+1])[0,0],
                                   signed_xyef=(abs(np.r_[d,d@R])-r).tolist())
   return out
def arm(name,bill,RAD):
   X,I=pair(bill=bill)
   Y,J,n,clauses=dagsolve(C,X,I,RAD)
   Z=X.copy();Z[J]=Y[len(I):]
   special={}
   if bill=='cut':
      assert set(A[7:11].ravel()).issubset(set(J))
      B0=q[193,:2]+(C-L)*c*e
      dn=(Z[203,1]-B0[1]-h-.5)/c
      up=(Z[203,0]-(q[204,:2]+(C-L)*c*e)[0]+h+.5)/s
      for i in [191,192,193,204]:
         Z[i,:2]=q[i,:2]+(C-L)*c*e+f*(dn if i!=204 else up)
      Y=Z[np.r_[I,J]]
      special=dict(down=dn,up=up,contacts=details(Z))
      for i,j in [(193,203),(203,204)]:
        assert abs(sat(Z[i:i+1],Z[j:j+1])[0,0])<1e-10
   uv={int(i):p for i,p in zip(tilt,initial())}
   pos=Z[J,:2]@R
   off=pos-np.array([uv[i]for i in J])
   assert abs(off[:,0]).max()<1.e-9 and abs(off[:,1]).max()<=RAD+1.e-9
   assert all(pos[b,1]>=pos[a,1]+1-1.e-9 for b in range(len(J))for a in range(b)
       if abs(pos[a,0]-pos[b,0])<1.-1.e-10)
   caps=[]
   for delta in [50000,500000]:
      impossible=relax(X[I],W,delta,RAD+delta/B)
      survived=[x for x in clauses if impossible(x)]
      drops=reduced(survived)
      caps.append(dict(delta=delta/B,cap=226-drops,failed_sets=survived))
   assert caps[0]['cap']==len(Y)
   hard=audit(root/name,Y)
   print(name,len(Y),n,len(clauses),[z['cap']for z in caps],hard['v20']['side'])
   return dict(registration=RAD,paid=J.tolist(),missing=np.setdiff1d(tilt,J).tolist(),host=I.tolist(),
              max_slide=float(abs(off[:,1]).max()),calls=n,clauses=len(clauses),
              bounds=caps,hard=hard,**special)
def main():
  output=dict(pins=pins,material=W,workbox=C,donor_side=L,seed=0,stochastic=False,
    c=c,s=s,h=h,v=v,angle=t,source=audit(root/'source',q,L+1e-5,L))
  assert len(tilt)==54 and len(axis)==173
  for bill in ['cut','erase','rattle']:
    X,I=pair(L,bill)
    output[bill+'_wide']=audit(root/(bill+'_wide'),X[np.r_[I,tilt]],L+1.e-5,L)
    for name,r in [('local',1/(c+s)),('free',32.)]:
       key=bill+'_'+name
       output[key]=arm(key,bill,r)
  p=root/'receipt.json'
  p.write_text(json.dumps(output,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
  print(sha(p),'CPU',process_time()-tick,'RSS',resource.getrusage(0).ru_maxrss)
if __name__=='__main__':main()

