"""Verify original n106 and six disjoint conditional four-body width clamps. No n105 pose reads/fits."""
import csv,io,sys,json,math,hashlib
from pathlib import Path
import numpy as np,pandas as pd,mpmath as mp
from scipy.sparse.csgraph import connected_components
from autoresearch.common.metric_v20 import evaluate_single_puzzle
iv=mp.iv;iv.dps=65;Q=iv.mpf;hf=Q('.5')
def enclosure(x,d):
 scale=10**d
 aa=math.floor(float(x.a)*scale)-1;bb=math.ceil(float(x.b)*scale)+1
 while Q(aa+1)/scale<=x.a:aa+=1
 while Q(bb-1)/scale>=x.b:bb-=1
 assert Q(aa)/scale<=x.a and Q(bb)/scale>=x.b
 return [str(aa),str(bb)]
def run(src):
 with src.open('rb') as f:
  head=f.readline();R=[];
  for l in f:
   if l.split(b',',2)[1]==b'106':R.append(l)
   if len(R)==106:break
 B=head+b''.join(R);rows=list(csv.DictReader(io.StringIO(B.decode())));ck={}
 assert len(R)==106 and [int(r['square_id']) for r in rows]==list(range(106))
 for route in ['decimal','default','round_trip']:
  rr=rows if route=='decimal' else pd.read_csv(io.BytesIO(B),float_precision=None if route=='default' else route).astype(str).to_dict('records')
  _,_,s,reason=evaluate_single_puzzle(106,rr);assert reason=='ok';ck[route]={'side':s,'reason':reason}
 W0=Q(ck['decimal']['side']);W=Q('10.7893037837');delta=W0-W;z=[tuple(Q(r[n]) for n in ('x','y','angle')) for r in rows];t=[]
 sets=[[35,86,87,44],[34,88,89,52],[32,90,91,59],[29,94,95,65],[25,96,97,70],[7,104,105,79]];assert len(set(sum(sets,[])))==24
 for A,i,j,Bid in sets:
  assert rows[A]['angle']=='0.0' and rows[Bid]['angle']=='0.0' and rows[i]['angle']==rows[j]['angle']
  th=z[i][2];ux=iv.sin(th);uy=-iv.cos(th);l=[A,i,j,Bid]
  def project(k):
   x,y,t=z[k];a,b=iv.cos(t),iv.sin(t);return x*ux+y*uy,hf*(abs(ux*a+uy*b)+abs(-ux*b+uy*a))
  vals=[project(k) for k in l];seps=[v[0]-u[0]-v[1]-u[1] for u,v in zip(vals,vals[1:])]
  assert all(s.a>=0 and s.b<Q('0.000000000000005') for s in seps)
  dx=z[Bid][0]-z[A][0]-delta;dy=z[Bid][1]-z[A][1]+delta;assert dx>1 and dy< -1
  # The nearest opposing corners of two axis-aligned unit teeth at this mount.
  D=iv.sqrt((dx-1)**2+(-dy-1)**2)
  assert Q('1.9556606283')<D and D<Q('1.9556606284')
  t.append(dict(ids=l,original_gaps_times_1e18=[enclosure(s,18) for s in seps],target_tip_distance_times_1e12=enclosure(D,12)))
 # Diagnostic connectivity at a disclosed threshold, not used to infer proof.
 p=np.array([[float(r[k]) for k in ('x','y','angle')] for r in rows]);a=p[:,2];c=np.cos(a)[:,None];s=np.sin(a)[:,None];dx=p[:,0,None]-p[:,0];dy=p[:,1,None]-p[:,1];ff=np.maximum(abs(dx*c+dy*s),abs(-dx*s+dy*c));gg=np.maximum(ff,ff.T)-.5*(1+abs(np.sin(a[:,None]-a))+abs(np.cos(a[:,None]-a)));edges=(gg<.003)&(np.hypot(dx,dy)<1.55)
 def components(ids):
  n,L=connected_components(edges[np.ix_(ids,ids)],directed=False);return [[int(x) for x in np.asarray(ids)[L==k]] for k in range(n)]
 cutoff=(Q(19)+iv.sqrt(Q(7)))/2
 return dict(source_n=106,n_target=105,group_sha256=hashlib.sha256(head+b''.join(R)).hexdigest(),routes=ck,n105_numeric_comparator='10.7893037837 (from owner scalar only; target poses never parsed)',fixed_bank_mount='NW 36-tile bank and SE 45-tile bank translated by (+delta/2,-delta/2) and (-delta/2,+delta/2) respectively in original centered box; all tooth orientations stay exactly upright',target_delta_times_1e12=enclosure(delta,12),quartets=t,ideal_clamp_break_even_scale_1e12=enclosure(cutoff,12),native_order_check='Same literal rung angle yields one signed common normal placing tooth, two units, tooth in order with strictly nonnegative projected gaps at the source. Intervals for signed gaps are in units 1e-18.',target_shortfall='strictly >0.0443393716 on each surviving common-normal route',tilted_graph_components=components(range(84,106)),after_removing_96=components([k for k in range(84,106) if k!=96]),graph_threshold='pair SAT gap <.003 AND raw center distance <1.55; diagnostic, not used in bound',surviving_disjoint_quartets_after_at_most_one_deletion=5,status='reject unchanged-support collective retraction; no n105 packing or impossibility claim and no fitting')
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),indent=2))
