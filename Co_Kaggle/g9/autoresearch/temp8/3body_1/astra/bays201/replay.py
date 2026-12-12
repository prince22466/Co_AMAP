import sys,math,json,hashlib,csv,subprocess
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import numpy as np,pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
from experiment import run,bases,E0,E1

def need(ok,m):
 if not ok:raise ValueError(m)
def raw(f):return [dict(square_id=str(i),**r) for i,r in enumerate(csv.DictReader(f.open()))]
def rational_sites(p,a,edges,M,origin):
 # Rational first 11 Taylor terms on |a|<1, with each remainder <1/22! ;
 # centers and marker origins are the exact specified decimal strings, so 1e-8 dominates angle errors.
 need(abs(a)<1,'angle');s=sum((-1)**i*a**(2*i+1)/math.factorial(2*i+1) for i in range(11));c=sum((-1)**i*a**(2*i)/math.factorial(2*i) for i in range(11));s=F(round(s*10**15),10**15);c=F(round(c*10**15),10**15);n=0;cert=[];H=F('0.49999999')
 for i in range(M):
  for j in range(M):
   x,y=origin[0]+i,origin[1]+j
   for l,r in edges:
    dx=x-p[l][0];dy=y-p[l][1];vx=p[r][0]-p[l][0];vy=p[r][1]-p[l][1];lo,hi=F(0),F(1)
    for ax,ay in [(c,s),(-s,c)]:
     h=dx*ax+dy*ay;b=vx*ax+vy*ay
     if not b:
      if abs(h)>=H:lo,hi=1,0
     else:
      q,t=sorted(((h-H)/b,(h+H)/b));lo=max(lo,q);hi=min(hi,t)
    if lo<hi:cert.append([i,j,l,r,str((lo+hi)/2)]);n+=1;break
 return n,cert

def swept_margin(A,B,other):
 shifts=np.array([A[:2]-other[:2],B[:2]-other[:2]]);delta=B[:2]-A[:2];cols=[A[2],other[2],math.atan2(delta[1],delta[0])+math.pi/2];best=-1e9
 for angle in [cols[0],cols[0]+math.pi/2,cols[1],cols[1]+math.pi/2,cols[2]]:
  n=np.array([math.cos(angle),math.sin(angle)]);dots=shifts@n;h=sum(.5*(abs(math.sin(t-angle))+abs(math.cos(t-angle))) for t in (A[2],other[2]));best=max(best,min(dots)-h,-max(dots)-h)
 return best

def check(src):
 need(hashlib.sha256(src.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','incorrect baseline');run();tab=json.load(open('result.json'));out=[];pins={};wants={200,201};
 for z in tab:
  L=4.75 if z['mode']=='toy' else 14.705;M=math.floor(L);a,p,_=bases(L,z['mode']);six=np.c_[p,np.repeat(a,6)];f=Path(z['file']);rows=raw(f);n=len(rows);wants.add(n);_,_,side,why=metric(n,rows);need(why=='ok','raw reject');ds={};
  for key,prec in [('default',None),('round_trip','round_trip')]:
   fr=pd.read_csv(f,float_precision=prec).astype(str);fr.insert(0,'square_id',list(map(str,range(n))));_,_,ss,why=metric(n,fr.to_dict('records'));need(why=='ok','parser reject');ds[key]=ss
  so=Path(z['mode']+'_sockets.csv');np.savetxt(so,six,fmt='%.17g',delimiter=',',header='x,y,angle',comments='');sraw=raw(so);need(all(all(sraw[i][k]==rows[i][k] for k in ('x','y','angle')) for i in range(5)),'socket mismatch');pos=[[F(t['x']),F(t['y'])] for t in sraw];origin=[F(str(v)) for v in z['grid_origin']];need(all(F(str(L))-M<v<1 for v in origin),'bad marker translation');eq=E0 if z['arm']=='split' else E1;cnt,cert=rational_sites(pos,F(sraw[0]['angle']),eq,M,origin);need(cnt==z['strict_buried_sites'],'buried-site replay mismatch');pins[f.stem]=cert
  comp=np.array([[float(r[k]) for k in ('x','y','angle')] for r in rows[5:]]);mc=min(swept_margin(six[l],six[j],u) for l,j in eq for u in comp);need(mc>1e-8,'sweep against complement');route=z['route'];md=None
  if route:
   md=1e9
   for old,new in zip(route,route[1:]):
    l=old.index(-1);r=new.index(-1);need(tuple(sorted((l,r))) in eq,'bad move');
    for k in range(6):
     if k not in (l,r):md=min(md,swept_margin(six[r],six[l],six[k]))
   need(md>1e-8,'sweep against occupants')
  out.append(dict(file=f.name,n=n,side=side,routes=ds,pins=cnt,score_count_cap=M*M-cnt+5,route_length=len(route)-1 if route else None,margin_to_furniture=mc,margin_to_other_movers=md))
 old={};g={n:[] for n in wants}
 for r in csv.DictReader(src.open()):
  k=int(r['n']);
  if k in g:g[k].append(r)
  if k>max(wants):break
 for n in sorted(wants):
  if g[n]:_,_,s,why=metric(n,g[n]);need(why=='ok','S13 rejected');old[n]=s
  else:old[n]=str(math.ceil(math.sqrt(n)))
 for z in out:z['gain']=str(D(old[z['n']])-D(z['side']))
 Path('pins.json').write_text(json.dumps(pins,indent=2)+'\n');return dict(s13=old,fixtures=out,pin_certificate_sha256=hashlib.sha256(Path('pins.json').read_bytes()).hexdigest())
if __name__=='__main__':print(json.dumps(check(Path(sys.argv[1])),indent=2))
