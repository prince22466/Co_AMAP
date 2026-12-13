"""Finite two-tilted lower witnesses only; never use n17 or other source positions."""
from lift import *
def columnrules(q,swap=False):
 ngrid=99;pad=3e-7;L0=float(L);X=np.linspace(.5+2*pad,L0-.5-2*pad,ngrid);lo=[];hi=[]
 for aa in q:
  cx,cy,c,s=map(float,aa)
  if swap:cx,cy=cy,cx;c,s=s,c
  R=(1+abs(c)+abs(s))*.5+pad;u=np.array([[1.,0.],[0,1.],[c,s],[-s,c]]);u*=np.where(u[:,1]>=0,1.,-1.)[:,None];u=u[u[:,1]>1e-12];dx=X-cx
  h=((R-u[:,0,None]*dx)/u[:,1,None]).min(0);l=((-R-u[:,0,None]*dx)/u[:,1,None]).max(0);outside=(abs(dx)>R)|(h<l);lo.append(np.where(outside,L0+1,cy+l));hi.append(np.where(outside,L0+2,cy+h))
 Y=[]
 for i,x in enumerate(X):
  intervals=sorted(zip([l[i] for l in lo],[h[i] for h in hi]));end=L0-.5-2*pad;start=.5+2*pad;ys=[]
  for a,b in intervals+[(end+pad,end+2*pad)]:
   while start<=min(a-pad,end):ys.append(start);start+=1+pad
   start=max(start,b+pad)
  Y.append(ys)
 dp=np.zeros(ngrid+1,dtype=int);sel=[[] for _ in dp]
 for i,x in enumerate(X):
  k=np.searchsorted(X,x-1-pad,side='right');val=len(Y[i])+dp[k]
  if val>dp[i]:dp[i+1]=val;sel[i+1]=sel[k]+[i]
  else:dp[i+1]=dp[i];sel[i+1]=sel[i]
 return [(y,x,0.) if swap else (x,y,0.) for j in sel[-1] for x in [X[j]] for y in Y[j]]
def main(o):
 G=json.loads((o/'lifts.json').read_text());best=(-1,None);stats={};e=0
 for ent in G['patterns']:
  attr=[des(r)[:2]for r in ent['tiles']]
  for r in ent['states']:
   if r['type']!='certified_fixed_lift_exclusion':continue
   coords=list(map(F,r['i']));q=[tuple(coords[2*i:2*i+2])+attr[i]for i in [0,1]]
   for flip in [False,True]:
    v=columnrules(q,flip);count=2+len(v);stats[count]=stats.get(count,0)+1
    if count<=best[0]:continue
    tile=[(float(x),float(y),np.arctan2(float(s),float(c))) for x,y,c,s in q]
    w=np.asarray(tile+v);bs=serialize(w);ck=verify(bs,count);e+=1
    if not all(t['reason']=='ok'for t in ck.values()):continue
    best=(count,dict(count=count,pattern=ent['pattern'],i=r['i'],flip=flip,upper=2+r['cut'][2],sha256=hashlib.sha256(bs).hexdigest(),v20=ck));(o/'lower.csv').write_bytes(bs)
 (o/'lower.json').write_text(json.dumps(dict(best=best[1],screened_columngrid_both_axes=stats,promising_scored=e,global_finite_pattern_upper=16),indent=2));print(best)
if __name__=='__main__':main(Path(sys.argv[1]))
