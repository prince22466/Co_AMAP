"""Finite conditional dual certificate: centers free, all schedules deleted, frozen
angles PLUS one chosen, signed separating axis per pair. Box bounded by 9."""
import csv,math,json,sys
from fractions import Fraction as F
from pathlib import Path
from replay import signed_trig,need
Q=10**12;H=10**9;B=9
def matrix(f):
 rr=list(csv.DictReader(open(f)));n=len(rr);cs=[tuple(round(Q*t)for t in signed_trig(r['angle']))for r in rr];P=[tuple(F(r[k])for k in('x','y'))for r in rr];A=[];R=[]
 for i,(c,s)in enumerate(cs):
  for j,(C,S)in enumerate(cs[:i]):
   u=[(c,s),(-s,c),(C,S),(-S,C)];dx=P[i][0]-P[j][0];dy=P[i][1]-P[j][1];v=max(u,key=lambda v:abs(v[0]*dx+v[1]*dy));x,y=v
   if x*dx+y*dy<0:x=-x;y=-y
   # |u-round(u)|<1/Q in each component, true |center difference|<9 in either
   # direction; rounded support error <3/Q. Relax downward by 30/Q.
   A.append({2*i:x,2*i+1:y,2*j:-x,2*j+1:-y});R.append((Q*Q+abs(c*C+s*S)+abs(c*S-s*C))//(2*Q)-30)
  h=(abs(c)+abs(s))//2-2
  for k in (0,1):
   A.extend([{2*i+k:Q},{2*i+k:-Q,2*n:Q}]);R.extend([h,h])
 return 2*n+1,A,R
def generate():
 import numpy as np
 from scipy.sparse import coo_matrix
 from scipy.optimize import linprog
 out={}
 for f in sorted(Path('.').glob('n57_*.csv')):
  m,A,b=matrix(f);rows=[];cols=[];v=[]
  for t,e in enumerate(A):
   for j,x in e.items():rows.append(t);cols.append(j);v.append(-x/Q)
  M=coo_matrix((v,(rows,cols)),shape=(len(A),m)).tocsr()
  lp=linprog(np.r_[np.zeros(m-1),1],A_ub=M,b_ub=-np.array(b,dtype=float)/Q,bounds=[(0,9)]*m,method='highs');need(lp.success,'LP')
  l={str(j):round(-H*x)for j,x in enumerate(lp.ineqlin.marginals) if -H*x>.5};out[f.name]=l
 Path('face_dual.json').write_text(json.dumps(out,sort_keys=True))
def verify():
 out={};w=json.load(open('face_dual.json'))
 for f,l in w.items():
  m,A,b=matrix(f);r=[0]*m;r[-1]=Q*H;v=0
  for j,y in l.items():
   j=int(j);need(0<=j<len(A)and type(y)is int and y>=0,'dual weight');v+=y*b[j]
   for i,x in A[j].items():r[i]-=y*x
  v+=B*sum(min(x,0)for x in r);out[f]={'active_dual_rows':len(l),'lower_side_if_below_9_and_frozen_faces':str(F(v,Q*H)),'rounded_down_to_9_decimals':v*10**9//(Q*H)/10**9};need(v>8*Q*H,'scope lower bound')
 return out
if __name__=='__main__':
 if '--generate'in sys.argv:generate()
 print(json.dumps(verify(),indent=2))
