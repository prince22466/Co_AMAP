"""One fixed-mean, free-center LP adequacy check on the post-hoc 29 decoy."""
import csv,math,sys,json,hashlib
from pathlib import Path
from decimal import Decimal as D
import numpy as np,pandas as pd
from scipy.optimize import linprog
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
def need(k,m):
 if not k:raise ValueError(m)
def route(f):
 rows=list(csv.DictReader(open(f)));r={}
 for k,p in [('raw',None),('round_trip','round_trip'),('default',None)]:
  rr=rows if k=='raw'else pd.read_csv(f,float_precision=p).astype(str).to_dict('records');_,_,s,msg=metric(len(rr),[dict(v,square_id=str(i))for i,v in enumerate(rr)]);need(msg=='ok',f'{f}: {msg}');r[k]=s
 return r
def axes(a,b,delta):
 th=np.array([a,a+np.pi/2,b,b+np.pi/2]);ax=np.c_[np.cos(th),np.sin(th)];ax*=np.sign(ax@delta)[:,None];rad=.5+.5*(abs(np.cos(a-b))+abs(np.sin(a-b)));return ax,rad
def data(f):
 R=list(csv.DictReader(open(f)));need(len(R)==29,'source');q=np.array([[float(r[k])for k in ('x','y','angle')]for r in R]);q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4;return q
def clusters(a):
 ix=np.argsort(a);groups=[]
 for i in ix:
  if not groups or abs(a[i]-a[groups[-1][0]])>math.radians(.06):groups.append([])
  groups[-1].append(int(i))
 return groups
def geometry(q):
 n=len(q);a=q[:,2];groups=clusters(a);aa=np.array([sum(a[g])/len(g) for g in groups]);bearing=a.copy()
 for g,t in zip(groups,aa):bearing[g]=t
 M=[];rhs=[];poss=[]
 for i in range(n):
  for j in range(i):
   d=q[i,:2]-q[j,:2];axs,rad=axes(a[i],a[j],d);g=axs@d-rad;k=np.argmax(g);ax,r=axes(bearing[i],bearing[j],d);w=np.zeros(2*n+1);w[2*i:2*i+2]=-ax[k];w[2*j:2*j+2]=ax[k];M.append(w);rhs.append(-r-3e-7)
   if g[k]<.006 and (bearing[i]!=0 or bearing[j]!=0):
    for k2 in range(4):
     ang=np.rad2deg(np.arccos(np.clip(abs(axs[k2]@axs[k]),0,1)))
     if ang>10:poss.append((float(-g[k2]),int(i),int(j),int(k),int(k2),float(ang)))
 h=.5*(abs(np.cos(bearing))+abs(np.sin(bearing)))
 for k in range(2*n):
  w=np.zeros(2*n+1);w[k]=1;w[-1]=-1;M.append(w);rhs.append(-h[k//2]-3e-7)
 o=linprog(np.r_[np.zeros(2*n),1],np.array(M),np.array(rhs),bounds=[(float(v)+3e-7,None)for v in np.repeat(h,2)]+[(0,None)],method='highs',options={'primal_feasibility_tolerance':1e-9});need(o.success,'compressed LP');r=np.c_[o.x[:-1].reshape(n,2),bearing];return r,groups,aa,sorted(poss)[0],float(o.fun),float(np.max(np.array(M)@o.x-np.array(rhs)))
def go(f,G=False):
 q=data(f);r,gr,a,sw,E,vi=geometry(q);out=Path('compressed29.csv')
 if G:np.savetxt(out,r,fmt='%.17g',delimiter=',',header='x,y,angle',comments='')
 else:need(np.allclose(pd.read_csv(out,float_precision='round_trip').to_numpy(),r,atol=2e-8,rtol=0),'LP replay')
 source=route(f);z=route(out)
 return dict(source_SHA=hashlib.sha256(f.read_bytes()).hexdigest(),source=source,groups=gr,mean_degrees=list(np.rad2deg(a)),guard=3e-7,computed_side=E,worst_LP_violation=vi,result=z,within_0_001=all(D(z[k])<D(source[k])+D('.001')for k in z),reference_scalar_only='5.9338334626769332',reference_coordinates_read=False,source_contact_alt=dict(required_additional_projection=sw[0],ids=list(sw[1:3]),old_new_axis_indices=list(sw[3:5]),axes_degrees=sw[5]),switched_case_solved=False)
if __name__=='__main__':print(json.dumps(go(Path(sys.argv[1]),'--generate'in sys.argv),indent=2))
