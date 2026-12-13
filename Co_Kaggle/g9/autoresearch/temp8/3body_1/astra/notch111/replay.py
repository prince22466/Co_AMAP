"""Recompute the finite choice, including the omitted-tip counterfactual, and the integer exclusions."""
from solve import *
from strip import strips
from autoresearch.common.metric_v20 import evaluate_single_puzzle
def need(x,msg):
 if not x:raise ValueError(msg)
def verify(mode):
 b,d,L0=make(mode);rr=list(csv.DictReader(open(mode+'.csv')));er=[{'square_id':str(i),**r} for i,r in enumerate(rr)];n=len(rr)
 exact=evaluate_single_puzzle(n,er); pp=np.array([[float(r[k]) for k in ('x','y','angle')] for r in rr]); c=checks(pp)
 need(exact[3]=='ok' and all(v['reason']=='ok' and float(v['side'])<=L0 for v in c.values()),'witness invalid')
 need(np.max(np.abs(b-pp[:len(b)]))<4e-14,'skeleton mismatch')
 return dict(n=n,base=len(b),exact=exact[2],routes=c)
def main():
 su={}
 for mode in ('balanced','truncate','tips'):
  b,d,LL=make(mode);pts=outer(b,LL);caps=[]
  for p in pts:
   o=[strips(p[:,::-1] if sw else p,rot)['cap'] for sw in (False,True) for rot in (False,True)];caps.append(min(o))
  su[mode]=dict(skeleton=len(b),component_upper=caps,upper=len(b)+sum(caps))
 b,d,LL=make('tips');pts=outer(b,LL);qs=candidates(b,LL,pts)
 tx=LL/2+np.array([-1,1])*6*P/math.sqrt(2); ty=LL/2
 boxes=[(p.min(0)-H//2,p.max(0)+H//2) for p in pts]; ds=[]
 for i in [2,3]:
  a,z=boxes[i]
  for j,(aa,zz) in enumerate(boxes):
   if i!=j:
    gap=np.maximum(0,np.maximum(aa-z,a-zz));ds.append(int(gap@gap))
 need(min(ds)>2*S*S,'the two large pockets may interact with another pocket')
 count=[];without=[];hits=[]
 for q in qs:
  gone=(abs(q[:,2]-math.pi/4)<1e-10)&(abs(q[:,1]-ty)<1e-10)&(np.min(abs(q[:,0,None]-tx),axis=1)<1e-10)
  a,d0,_=clique(q,4.0);c,d1,_=clique(q[~gone],4.0);need(d0 and d1,'finite search timed out');count.append(len(a));without.append(len(c));hits.append(int(gone.sum()))
 need(su['balanced']['upper']==106 and su['truncate']['upper']==106 and su['tips']['upper']==111,'upper changed')
 need(sum(count)+len(b)==109 and sum(without)+len(b)==107,'neighborhood changed')
 return dict(integer_screens=su,open_lobe_box_microns=[[a.tolist(),z.tolist()] for a,z in (boxes[2],boxes[3])],open_lobe_minimum_cross_component_distance_squared_micron=min(ds),finite=dict(per_component=count,without_original_tips=without,n_removed=hits),witnesses={m:verify(m) for m in ['toy','toyfull','toywide','toywidefull','tips']})
if __name__=='__main__':print(json.dumps(main(),indent=2))
