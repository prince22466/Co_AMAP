from experiment import *
from scipy.spatial import cKDTree
def choose(k,t,mode):
 i,j,q,r,c,holes=create(t,k,True);q[:,2]=abs(q[:,2]) if mode=='one' else q[:,2];on=np.isin(j,r)|np.isin(i,c);net=np.where(on)[0].tolist();other=np.where(~on)[0];T=12.997998
 def fit(ix):
  a=np.array(sorted(ix));return solve(i[a],j[a],q[a],r,c,True,top=T,fix=T)
 w,s,iterations=fit(net)
 if w is None:return dict(net_fixed_target=False)
 # No square is frozen: every added backing tile re-solves every net pose plus existing backing.
 save(f'fixednet_{mode}.csv',w);idx=np.array(net);single=[]
 for v in other:
  op,ss,_=fit([*net,v])
  if op is not None:single.append(int(v))
 reject=sorted(set(map(int,other))-set(single))
 # Occupy cells distant from the junction conflicts first; then add closer cells.
 o=sorted(single,key=lambda v:(-min([abs(i[v]-x)+abs(j[v]-y)for x in c for y in r]),i[v]+j[v],i[v]));cur=net[:];best=w
 def admit(block):
  nonlocal cur,best
  if not block:return
  ww,why,it=fit(cur+block)
  if ww is not None:cur+=block;best=ww;return
  if len(block)>1:admit(block[:len(block)//2]);admit(block[len(block)//2:])
 admit(o)
 idx=sorted(cur);save(f'occupancy_{mode}.csv',best);Path(f'indices_{mode}.json').write_text(json.dumps([[int(i[v]),int(j[v])]for v in idx]))
 return dict(profile=k,theta=t,net_fixed_target=True,bare=48,single_eligible=len(single),single_ineligible=reject,count=len(cur),upright=int((abs(best[:,2])<1e-10).sum()),mixed=int((best[:,2]>0).sum()),negative=int((best[:,2]<0).sum()),L=T,junctions=[[int(a),int(b)]for a in c for b in r])
if __name__=='__main__':
 z={tag:choose(k,t,tag)for k,t,tag in [(3,21,'turn'),(3,21,'one')]};print(z);Path('occupancy.json').write_text(json.dumps(z,indent=2))
