"""Independent integer/rational audit of finite floorplan bound; no LP/MILP solve."""
import hashlib,sys,csv,math,json,io
from pathlib import Path
from fractions import Fraction as F
import numpy as np,pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
from control import verify,guillotine,blocks,disjoint,in_box
from decode import search,mixed
from preflight import make
Q=10**6;W=22_820_000;G=499;BUD=W*W-G*Q*Q
def need(o,m):
 if not o:raise ValueError(m)
def route(f):
 rr=list(csv.DictReader(open(f)));r={}
 for label,mode in [('raw',None),('round_trip','round_trip'),('default',None)]:
  rs=rr if label=='raw'else pd.read_csv(f,float_precision=mode).astype(str).to_dict('records');_,_,s,msg=metric(len(rs),[dict(z,square_id=str(i))for i,z in enumerate(rs)]);need(msg=='ok',f'{f} {msg}');r[label]=s
 return r
def charges(t,ds):
 waste=t['w']*t['h']-t['k']*Q*Q;need(waste>=0,'negative waste');out=[];bbox=[]
 for d in ds:
  tag,m,*unused=d
  # The actual active certificate uses symmetric axis scales exclusively.
  need(d[1]==d[2],'expected equal x and y scale');cap=W*m//Q;rem=(cap+1)*Q-W*m
  def f(x):
   if tag=='u':
    need(d[3]==1,'only conjugate');return cap-(m*(W-x)//Q)if 2*x>W else m*x//Q
   if tag=='boost':return (10*m*x+rem-1)//(10*Q)
   if tag=='budget':need(d[3]==0,'waste-only');return (m*x*BUD+(rem-1)*waste)//(Q*BUD)
   raise ValueError(tag)
  out.append(f(t['w'])*f(t['h']));bbox.append(cap*cap)
 return out,bbox
def dual(rows,raw,grant=0,mixed=False):
 ds=[v[0]for v in raw];Y=[v[1]for v in raw];need(all(type(y)is int and y>=0 for y in Y),'dual multipliers')
 if mixed:ds=ds[1:];Y=Y[1:]
 vals=[]
 for p in rows:
  t=dict(p);delta=grant if t['label'][0]=='donor'else 0;t['w']-=delta;t['h']-=delta;A,B=charges(t,ds)
  if mixed:
   A=[-t['mixed'],*A];B=[-2,*B];ys=[raw[0][1],*Y]
  else:ys=Y
  vals.append(F(t['k'])-sum(F(y*c,10**8*abs(b))for y,c,b in zip(ys,A,B)))
 residual=max(F(0),max(vals));total=sum(F(y*b,10**8*abs(b))for y,b in zip(ys,B))+10*residual
 need(total<499,'no strict conditional contradiction')
 return dict(exact_hypothetical_upper=str(total),decimal=float(total),exhaustive_frozen_rows=len(rows),positive_residual_adjustment=str(10*residual),verified_conclusion='cannot hold 499')
def cutoff(src,original):
 import preflight as P
 global W,BUD
 check=json.load(open('upper_cutoff_check.json'));old=W;W=P.W=check['W'];BUD=W*W-G*Q*Q
 try:
  items,b=P.make(src);assert len(items)==check['rows'];D=[d for d,y in original];Y=[y for d,y in original];rr=[charges(t,D)[0]for t in items];bb=charges(items[0],D)[1];ll=[F(y,10**8*h)for y,h in zip(Y,bb)];ub=sum(f*b for f,b in zip(ll,bb))+10*max([F(0)]+[t['k']-sum(f*c for f,c in zip(ll,rr[i]))for i,t in enumerate(items)]);need(str(ub)==check['fixed_original'],'fixed cutoff check');D=[d for d,y in check['weights']];Y=[y for d,y in check['weights']];rr,bb=P.amounts(items,D);ll=[F(y,10**8*abs(b))for y,b in zip(Y,bb)];ub2=sum(f*b for f,b in zip(ll,bb))+10*max([F(0)]+[t['k']-sum(f*row[i]for f,row in zip(ll,rr))for i,t in enumerate(items)]);need(str(ub2)==check['rebuilt']and ub2>=499,'refit cutoff check');return dict(rounded_above_S13='22.827002',original_conditional_upper=str(ub),rebuilt_conditional_upper=str(ub2),original=float(ub),rebuilt=float(ub2),excludes_499=False)
 finally:W=P.W=old;BUD=W*W-G*Q*Q
def main(src):
 ds=json.load(open('fixture.json'));p=[t[2:]for t in ds['rooms']];control=verify(ds);rc,nodes=search(p,ds['L']);q,w=mixed(p,rc);check=io.StringIO();np.savetxt(check,q,fmt='%.17g',delimiter=',',header='x,y,angle',comments='');need(check.getvalue().encode()==Path('control433.csv').read_bytes(),'blind size decoder reconstruction');need(not blocks([a[1:]for a in rc]),'composite rotor');v,st=guillotine(p,ds['L'],ds['L'],w);need(v==406 and len(q)==433,'weighted DP');control.update(reconstructed_nonslicing_count=len(q),area_weighted_slicing=v,blind_search_states=nodes,physical=route(Path('control433.csv')))
 regenerated,base=make(src);frozen=json.load(open('catalogue.json'));need(regenerated==frozen,'source/finite catalogue drift');j=json.load(open('preflight.json'));raw=[[j['definitions'][i],y]for i,y in j['resource']['dual_active']];need(raw[0][0]==['mix'],'mix multiplier');unconditional=dual(frozen,raw[1:]);robust=dual(frozen,raw[1:],grant=1000);restricted=dual(frozen,raw,mixed=True)
 # Earlier resource signatures are not room placements. Show a direct and exact
 # aggregate integer-inflation obstruction for their actual modules.
 examples={}
 for fi in ['normalized_only.json','before_cardinality_rounding.json','before_waste_rounding.json']:
  a=json.load(open(fi));ts=a['items'];n=sum(t['k']*t['qty']for t in ts);A=sum(math.ceil(F(t['w'],Q))*math.ceil(F(t['h'],Q))*t['qty']for t in ts);g=[sum((math.ceil(F(t[d],Q))*Q-t[d])*t['qty']for t in ts)for d in ['w','h']];examples[fi]=dict(resource_count=n,rooms=sum(t['qty']for t in ts),ceil_rectangle_area=A,axis_chain_inflation_at_most_microunits=g,ruled_out_by_direct_ceil=all(v<23*Q-W for v in g)and A>22**2)
 return dict(cutoff_check=cutoff(src,raw[1:]),control=control,S13_source_SHA=hashlib.sha256(src.read_bytes()).hexdigest(),working_side='22.820',baseline=base,own_control_grid_433='21',dual_6_to_10_two_mixed=restricted,dual_0_to_10_any_orientation_mix=unconditional,dual_0_to_10_grant_0_001_dimension_shrink=robust,example_relaxations=examples)
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))
