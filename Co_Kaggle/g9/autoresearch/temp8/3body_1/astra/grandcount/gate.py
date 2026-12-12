import os,json,math,sys,hashlib,subprocess
from pathlib import Path
from fractions import Fraction as Q
import itertools
def balance():
 # independent exact detailed balance for k=3 trials on 9 evenly spaced hard-rod sites.
 m=9;k=3;fast=Q(5,3);states=[tuple(x)for n in range(0,m+1)for x in itertools.combinations(range(m),n) if all(b-a>=2 for a,b in zip(x,x[1:]))];st=set(states);chk=0
 for s in states:
  ha=[x for x in range(m)if x not in s and tuple(sorted(s+(x,)))in st]
  if not ha:continue
  for x in ha:
   fwd=0;rev=0;n=len(s)
   for choices in itertools.product(range(m),repeat=k):
    hits=[a for a in choices if a in ha];B=len(hits)
    if x not in hits:continue
    ff=fast*Q(m*B,(n+1)*k)
    fwd+=Q(hits.count(x),B)*min(ff,1)
   fwd/=m**k
   for choices in itertools.product(range(m),repeat=k-1):
    B=1+sum(a in ha for a in choices);rr=1/(fast*Q(m*B,(n+1)*k));rev+=min(rr,1)
   rev/=m**(k-1)*(n+1);assert fwd==fast*rev;chk+=1
 return dict(states=len(states),directed_insertion_edges=chk,exact_flux_difference='0',trial_count=k,relative_state_activity=str(fast))
def run(work,binary):
 h=Path(__file__).parent;fr=json.loads((h/'freeze.json').read_text());work.mkdir(parents=True,exist_ok=True)
 def exe(arm,seed,N):
  S=work/('rod.'+arm+'.'+str(seed));wp=work/'rod.weights';subprocess.run([str(binary),'rod',arm,str(seed),str(N),str(wp),str(S)],check=True)
  rows=Path(str(S)+'.txt').read_text().splitlines();a=rows[0].split();return dict(geom_queries=int(a[0]),particle_pair_tests=int(a[1]),markov_steps=int(a[2]),round_trips=int(a[3]),low_entries=int(a[4]),high_entries=int(a[5]),accepted_births=int(a[6]),accepted_deaths=int(a[7]),accepted_single_moves=int(a[8]),best_rod_span=float(a[9]),weight_halvings=int(a[10]),counts=list(map(int,rows[1].split())))
 R=fr['rods'];tr=exe('train',R['training_seed'],R['training_query_budget']);arms={a:[exe(a,s,R['production_query_budget_per_arm_seed'])for s in R['production_seeds']]for a in ['flat','fixed','greedy']}
 w=list(map(float,(work/'rod.weights').read_text().split()));total=[sum(a['counts'][i] for a in arms['flat'])for i in range(len(w))]
 def diff(v):return [b-a for a,b in zip(v,v[1:])]
 ref=diff([n*math.log(8.5-n)-math.lgamma(n+1)for n in range(2,8)]);est=diff([math.log(z)-b for z,b in zip(total,w)])
 err=[u-v for u,v in zip(est,ref)];rts={a:sum(k['round_trips']for k in arm)for a,arm in arms.items()}
 for arr in arms.values():
  for f in arr:assert f['geom_queries']==950000 and sum(f['counts'])==f['markov_steps']
 rat=rts['flat']/rts['fixed'];success=max(map(abs,err))<=.16 and min(a['round_trips']for a in arms['flat'])>=8 and rat>=2
 result=dict(method='frozen hard-rod count histogram',discrete_proposal_flux=balance(),training=tr,frozen_count_weights=w,details=arms,exact_log_adjacent_volume_ratios=ref,estimated_log_adjacent_volume_ratios=est,adjacent_log_volume_errors=err,maximum_log_ratio_error=max(map(abs,err)),frozen_occupancy=[e/sum(total)for e in total],trips=rts,trips_ratio=rat,passed=success,square_optimizer_calls=0,s13_n26_scalar='5.6213203435596468',independent_training_queries_charged_per_arm=2800000,total_queries_with_training_per_arm=6600000)
 (work/'rod.json').write_text(json.dumps(result,indent=2));print('ratio',rat,'maxerr',max(map(abs,err)),'trips',rts,'gate',success)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]).resolve())
