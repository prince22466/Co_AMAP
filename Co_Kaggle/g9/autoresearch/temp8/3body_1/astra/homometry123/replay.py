"""One fixed family of homometric L inversions on the owned n122 source; no n123 pose rows."""
import csv,io,json,sys,hashlib,itertools,math
from pathlib import Path
from decimal import Decimal as Dec,getcontext
from collections import Counter
import mpmath as mp
import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle
getcontext().prec=100;iv=mp.iv;iv.dps=65;Q=iv.mpf
def encode(rows):
 s=io.StringIO();w=csv.DictWriter(s,fieldnames=rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows);return s.getvalue().encode()
def score(blob,n):
 out={}
 for name in ['literal','round_trip','default']:
  rr=list(csv.DictReader(io.StringIO(blob.decode()))) if name=='literal' else pd.read_csv(io.BytesIO(blob),float_precision=None if name=='default' else name).astype(str).to_dict('records')
  _,_,s,v=evaluate_single_puzzle(n,rr);assert v=='ok';out[name]={'width':s,'status':v}
 return out
def run(src,fixture_dir=None):
 with open(src,'rb') as f:
  header=f.readline();L=[]
  for line in f:
   if line.split(b',',2)[1]==b'122':L.append(line)
   if len(L)==122:break
 B=header+b''.join(L);r=list(csv.DictReader(io.StringIO(B.decode())))
 assert [int(z['square_id']) for z in r]==list(range(122)) and len({z['angle'] for z in r[97:]})==1 and all(z['angle']=='0.0' for z in r[:97])
 assert hashlib.sha256(B).hexdigest()=='afe06dcda0bf3eed7811deae4a232d8d895bbaf1514c0edb16baa26afdbc5d36'
 P=[tuple(Dec(z[k]) for k in ('x','y')) for z in r]
 D=1/iv.sqrt(Q(2));angle=Q(r[97]['angle']);cc=iv.cos(angle);ss=iv.sin(angle)
 def enc(x):return Q(str(x))
 for i,j in itertools.product(range(5),repeat=2):
  x,y=P[97+i+5*j];assert max(abs(enc(x)-(Q('.5')+(i-j)*D)),abs(enc(y)-(Q('.5')+(i+j-4)*D)))<Q('1e-14')
 assert abs(angle-iv.pi/4)<Q('1e-15')
 offs=sorted((x-X,y-Y)for x,y in P[:97]for X,Y in P[97:])
 # Exact closest mixed-pair-offset separation in L-infinity. Stop a scan only
 # once even x separation cannot improve the running (true) best pair.
 best=Dec(1000)
 for k,(x,y) in enumerate(offs):
  for X,Y in offs[k+1:]:
   if X-x>=best:break
   best=min(best,max(X-x,abs(Y-y)))
 assert len(offs)==2425 and best>Dec('.12132')
 def motif(i,j,u,v):
  ij=[(i,j),(i+u,j),(i,j+v)];ids=[97+x+5*y for x,y in ij]
  # Common literal orientation means all three world bounding-box halfwidths are equal.
  pivot=[min(P[k][z]for k in ids)+max(P[k][z]for k in ids)for z in (0,1)] # twice bbox center
  new=[(pivot[0]-P[k][0],pivot[1]-P[k][1])for k in ids]
  # Exact combinatorial coordinates: world axes (i-j,i+j), common scale 1/sqrt(2).
  ww=[(x-y,x+y) for x,y in ij];a=min(x for x,y in ww)+max(x for x,y in ww);b=min(y for x,y in ww)+max(y for x,y in ww)
  req=0;nchecks=0
  for (x,y),(X,Y) in zip(ww,new):
   # Doubled grain coordinates after literal-world-axis-box inversion on the ideal model.
   k=(a-x)+(b-y);l=(b-y)-(a-x);assert k%2 and l%2
   for I,J in itertools.product(range(5),repeat=2):
    if abs(k-2*I)>=2 or abs(l-2*J)>=2:continue
    ix=97+I+5*J;dx=enc(X-P[ix][0]);dy=enc(Y-P[ix][1])
    su=abs(dx*cc+dy*ss);sv=abs(-dx*ss+dy*cc)
    assert Q('.49999999999997')<1-max(su,sv) and Q('.24999999999997')<(1-su)*(1-sv)<Q('.25000000000003')
    req|=1<<(ix-97);nchecks+=1
  return sum(1<<(k-97)for k in ids),req,ids,new,nchecks
 results=[];total_checks=0
 for u,v in itertools.product([-1,1],repeat=2):
  M=[motif(i,j,u,v) for j in range(5)for i in range(5) if 0<=i+u<5 and 0<=j+v<5]
  assert len(M)==16;stats=Counter();minconf={};total_checks+=sum(m[4]for m in M)
  def dfs(next,mask,old,req,n):
   if n:
    b=(req&~old).bit_count();assert b>0
    stats[n]+=1;minconf[n]=min(b,minconf.get(n,999))
   for k in range(next,16):
    om,rm,*_=M[k]
    if not old&om:dfs(k+1,mask|1<<k,old|om,req|rm,n+1)
  dfs(0,0,0,0,0)
  assert dict(sorted(stats.items()))=={1:16,2:87,3:196,4:176,5:46,6:2}
  assert dict(sorted(minconf.items()))=={1:1,2:2,3:3,4:4,5:5,6:7}
  results.append({'orientation_signs':[u,v],'eligible_mask_count_by_copies':dict(sorted(stats.items())),'minimum_number_of_blocking_retained_grain_tiles_by_copies':dict(sorted(minconf.items())),'legal_nonempty_masks':0})
 fixture={};fixture_sets=[]
 for inv in [False,True]:
  z=[]
  for i,j in [(0,0),(3,0),(1,3)]:
   _,_,ids,new,_=motif(i,j,1,1)
   for k,xy in zip(ids,new):
    a=r[k].copy()
    if inv:a['x'],a['y']=map(str,xy)
    a.update(n='9',square_id=str(len(z)),id=str(len(z)));z.append(a)
  v=[(Dec(q['x']),Dec(q['y']))for q in z];sx=sum(x for x,y in v);sy=sum(y for x,y in v);fixture_sets.append([(9*x-sx,9*y-sy)for x,y in v])
  b=encode(z);name='inverted9' if inv else 'original9'
  if fixture_dir:Path(fixture_dir,name+'.csv').write_bytes(b)
  fixture[name]={'sha256':hashlib.sha256(b).hexdigest(),'routes':score(b,9)}
 A,Bp=fixture_sets
 def diff(P,Q):return max(min(max(abs(x-X),abs(y-Y))for X,Y in Q) for x,y in P)
 d4=min(diff([((y if t else x)*s,(x if t else y)*u)for x,y in A],Bp)for t,s,u in itertools.product((0,1),(-1,1),(-1,1)))
 assert d4>Dec('0.70710678')*9
 out=dict(control_D4_fixed_centroid_directed_Linf_hausdorff_lower='>0.70710678 over all eight D4 frames; not a rigid D4 copy',source_n122_sha256=hashlib.sha256(B).hexdigest(),source_routes=score(B,122),target_width='11.55',target_n123_scalar_from_parent='about 11.591378145',source_native_grain='25 tiles on 5x5 grid, common literal bearing; <1e-14 componentwise error to ideal centers',
  distinct_mixed_offset_pairs=len(offs),minimum_Linf_mixed_offset_separation_decimal=str(best),
  trial_family='Three edge-connected diamond squares in an L; invert around the WORLD-axis bounding-box center of each copy. All copies in one mask share its orientation; all four signs enumerated; no other tiles moved.',
  classes=results,interval_checked_new_to_old_collisions=total_checks,verified_literal_overlap='minimum nominal separating-axis penetration >0.49999999999997 and actual overlap area >0.24999999999997 for each counted new-to-old collision',
  real_arms={'unchanged':'122 legal, all three routes; no entrant search after transformed-candidate feasibility gate failed','single':'0/64 legal after inversion','simultaneous_2':'0/348 legal','simultaneous_3_to_6':'0/1680 legal'},
  cutout_control='Three copies alone (9 source squares): before/after all-copies inversion; fixed exterior deliberately absent only in this mechanism control. Not a real target result.',
  cutout=fixture,source_only=True,n123_poses_read=False,entrant_search_calls=0,status='Closed L family before entrant placement; no n123 offer, no exclusion for other motifs or donor rearrangements.')
 return out
if __name__=='__main__':print(json.dumps(run(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None),indent=2))
