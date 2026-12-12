"""Re-validate frozen endpoints; can read the entire output groups but only n54 in the source."""
from search55 import *
def read_pose(b):return np.array([[float(r[k]) for k in ('x','y','angle')] for r in csv.DictReader(io.StringIO(b.decode()))])
def graph(p,tol=.015):
 n=len(p);i,j=np.triu_indices(n,1);u,h=separating_axes(p,i,j);g=(u*(p[i,:2]-p[j,:2])).sum(1)-h
 return set(zip(map(int,i[g<tol]),map(int,j[g<tol])))
def centered(p):
 q=align(p);q[:,:2]-=length(p)/2;return q
def move_summary(don,p):
 z=centered(p);src=centered(don);best=None
 # Match 54 donors to any 54 finalists, minimizing over D4 and freely relabelling; no hidden reference.
 for f in [-1,1]:
  for k in range(4):
   w=z.copy();w[:,0]*=f;w[:,2]=np.arctan2(np.sin(w[:,2]),f*np.cos(w[:,2]))
   for _ in range(k):w[:,:2]=w[:,[1,0]]*[-1,1];w[:,2]+=np.pi/2
   dd=cdist(src[:,:2],w[:,:2]);i,j=linear_sum_assignment(dd);dist=dd[i,j];score=np.linalg.norm(dist)
   if best is None or score<best[0]:best=(score,dist,w[j])
 s,dist,w=best;ga,gb=graph(src),graph(w);aa=np.degrees(abs(fold(src[:,2]-w[:,2])));return dict(center_rms=float((dist**2).mean()**.5),max_center=float(dist.max()),moved_ge_p1=int((dist>=.1).sum()),angles_ge_2deg=int((aa>=2).sum()),donor_old_near_edges_lost=len(ga-gb),retained_set_new_near_edges=len(gb-ga),contact_symdiff=len(ga^gb))
def check(src,out):
 p,b=read54(src);spec=json.loads((out/'specs.json').read_text());seed=json.loads((out/'seeds.json').read_text());assert hashlib.sha256(b).hexdigest()==seed['donor_sha'];q=np.load(out/'starts.npy');assert hashlib.sha256(q.astype('<f8').tobytes()).hexdigest()==seed['input_hash']
 arms=[];raw=[];dig={}
 for m in [0,1]:
  ar=json.loads((out/f'arm_{m}.json').read_text());bb=(out/f'best_{m}.csv').read_bytes();ck=verify(bb,55);w=read_pose(bb);assert ck==ar['best'][2] and ar['best'][3]==hashlib.sha256(bb).hexdigest() and all(z['reason']=='ok' for z in ck.values());side=max(DD(z['side']) for z in ck.values());assert side==DD(ar['best'][0]);rr=json.loads(gzip.decompress((out/f'rows_{m}.json.gz').read_bytes()));raw.append(rr);it=ar['best'][1];g0=graph(q[it]);g=graph(w);ex,na,nd=contact_select(q[it],it);added=set(map(tuple,ex[:na].tolist()));lost=set(map(tuple,ex[na:].tolist()))
  arms.append(dict(arm=['direct','exchange'][m],side=str(side),goal=str(GATE),shortfall=str(side-GATE),pass_gate=side<=GATE,source_seed=spec[it],seed_index=it,v20=ck,sha256=ar['best'][3],evaluations=int(sum(sum(row['evals']) for row in rr)),polished=ar['polishes'],hard_refits=sum(row['v'] is not None for row in rr),geometry_vs_n54=move_summary(p,w),source_seed_contacts_lost=len(g0-g),source_seed_new_contacts=len(g-g0),winner_selected_exchange_contacts_formed=len(added&g),winner_selected_existing_contacts_opened=len((lost&g0)-g),all_4plus4_trials=sum(row['add_count']==row['drop_count']==4 for row in rr),best_per_family={j:min(row['v'] for row in rr if row['v'] is not None and spec[row['i']][0]==j) for j in ('construct','donor')}))
 dif=np.array([b['v']-a['v'] for a,b in zip(*raw) if a['v'] is not None and b['v'] is not None]);rp=dict(experiment='blind n54→55 count recovery',known_target_accessed=False,plan_sha256=hashlib.sha256((hh/'plan.json').read_bytes()).hexdigest(),donor=seed,equal_paired_starts=len(q),arms=arms,matched_hardfits=dict(count=len(dif),exchange_better=int(sum(dif< -1e-6)),ties=int(sum(abs(dif)<=1e-6)),direct_better=int(sum(dif>1e-6)),median_exchange_minus_direct=float(np.median(dif))),gate_reached=any(x['pass_gate'] for x in arms),aggregate_gain_claimed=False)
 (out/'checks.json').write_text(json.dumps(rp,indent=2));fs=['arm_0.json','arm_1.json','best_0.csv','best_1.csv','rows_0.json.gz','rows_1.json.gz','seeds.json','specs.json','checks.json'];seal={s:hashlib.sha256((out/s).read_bytes()).hexdigest() for s in fs};seal.update({s:hashlib.sha256((hh/s).read_bytes()).hexdigest() for s in ['plan.json','donor54.py','seeds55.py','search55.py','check55.py','run.sh']});(out/'seal.json').write_text(json.dumps(seal,indent=2));print(json.dumps(rp,indent=2))
if __name__=='__main__':check(*map(Path,sys.argv[1:3]))
