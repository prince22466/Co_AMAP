from escape import *
from functools import lru_cache
from fractions import Fraction as F
def checkcert(c):
 # Independent certificate replay, no scipy.
 R=c['rows'];D=c['rounded_normals_scale'];n=c['n'];den=0;ax=[[0,0] for i in range(n)];v=[[] for i in range(n)]
 for w,i,j,x,y,f in R:
  assert w>0;v[i].append((w,x,y))
  if j>=0:v[j].append((w,x,y));ax[i][0]-=w*x;ax[i][1]-=w*y;ax[j][0]+=w*x;ax[j][1]+=w*y
  else:ax[i][0]+=f*w*x;ax[i][1]+=f*w*y;den+=w*D*int(f>0)
 den-=sum(min(a,0) for z in ax for a in z);num=F(0);Q=10**16
 for zz in v:
  if zz:num+=min(F(sum(w*(abs(x*tx+y*ty)+abs(x*ty-y*tx)) for w,x,y in zz)*Q,2*(isqrt((tx**2+ty**2)*Q**2)+1)) for _,tx,ty in zz)
 val=num/den;assert val==F(c['exact_lower_fraction']);return val
def mincard(cuts,lowerr):
 # Dominated pair cover sets can be removed: any use can be replaced by a superset at equal cost.
 uni=set().union(*cuts);mask={e:sum(1<<i for i,z in enumerate(cuts) if e in z) for e in uni};cover=set(mask.values());keep=[m for m in cover if not any((m&h)==m and m!=h for h in cover)]
 opts=[[m for m in keep if (m>>j)&1] for j in range(len(cuts))];count=0
 @lru_cache(None)
 def feasible(rem,k):
  nonlocal count;count+=1
  if not rem:return True
  if not k:return False
  if max((m&rem).bit_count() for m in keep)*k<rem.bit_count():return False
  j=min((j for j in range(len(cuts)) if (rem>>j)&1),key=lambda j:len(opts[j]))
  return any(feasible(rem&~m,k-1) for m in sorted(opts[j],key=lambda m:-(rem&m).bit_count()))
 full=(1<<len(cuts))-1;no=not feasible(full,lowerr-1);yes=feasible(full,lowerr);assert no and yes
 return dict(minimum=lowerr,smaller_impossible=no,attained=yes,unpruned_edges=len(uni),nondominated_masks=len(keep),memo_states=count)
def main(src,out):
 z=json.loads((out/'selection.json').read_text());certs=json.loads(gzip.decompress((out/'trees.json.gz').read_bytes()));cuts=[edges(r) for r in certs];T=F('18.739305512003614');vals=[checkcert(c) for c in certs];assert all(v>T for v in vals);groups=[[tuple(x['edge']) for x in z[k]] for k in ['selected','decoy']];tar=set(groups[0]);assert all(tar&e for e in cuts) and all(any(e&tar=={x} for e in cuts) for x in tar)
 card=mincard(cuts,z['hitting_lower_bound']);p=read(src,[332])[332];real=[]
 for m in [0,1]:
  which=z[['selected','decoy'][m]];arm=json.loads((out/f'arm_{m}.json').read_text());rows=[];cc=[]
  for t,row in enumerate(arm['rows'][::2]):
   overrides={tuple(v['edge']):v['alternatives'][k][2] for v,k in zip(which,row['ks'])};rc=optimize(build(p,.32,overrides));val=checkcert(rc);cc.append(rc);rows.append(float(val))
  (out/f'branch_proofs_{m}.json.gz').write_bytes(gzip.compress(json.dumps(cc).encode(),mtime=0))
  bf=out/f'best_{m}.csv'
  if bf.exists():assert verify(bf.read_bytes(),332)==arm['v20']
  real.append(dict(mode=arm['name'],orientation_models_exact_lower=rows,closures=sum(x>float(T) for x in rows),status=[r['code'] for r in arm['rows']],valid_incumbents=sum('verified_old_new_gaps' in r for r in arm['rows']),best=arm.get('side'),strict_pass=bool(arm.get('side') and DD(arm['side'])<DD(str(z['source_side'])))))
 ans=dict(independent_minimum_hitting_number=card,minimum_certificate=float(min(vals)),maximum_certificate=float(max(vals)),unique_support_sets=len(set(cuts)),each_initial_single_closed=all(v['strong'] for v in z['singles']),smallest_found_oracle_escape=sorted(tar),each_member_essential_in_this_set=True,targeted_relaxation=z['oracle_lower_after'],decoy_hits=sum(bool(e&set(groups[1])) for e in cuts),arms=real);(out/'audit.json').write_text(json.dumps(ans,indent=2));print(json.dumps(ans,indent=2))
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
