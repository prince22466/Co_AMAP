from model import *
from embargo import arbitrary
from transfer_patch import verify,group,serialize
def metrics(q,t,H):
 i,j,e,N,w=sat(q,H);return dict(center_rmse=float(np.sqrt(((q[:,:2]-t[:,:2])**2).sum(1).mean())),angle_rmse=float(np.sqrt((ad(q[:,2]-t[:,2])**2).mean())),true_violation_loss=float((sum(e**2)+np.sum(w**2))/len(q)),largest_collision=float(e.max()),largest_wall=float(w.max()),overlap_pairs=int(sum(e>1e-8)))
def main(base,o):
 model=[np.load(o/f'weights_{i}.npz') for i in [0,1]];z=json.loads((o/'model_0.json').read_text());inp=np.load(o/'training_only.npz');lower=z['heldout_lower'];a=readgroups(base/'s13.csv',50,53);d={k:inp[k] for k in lower};d.update({str(n):a[n] for n in [50,53]})
 rows=[];sumry={}
 for kk,ref in d.items():
  gs=[];pm=0
  for k in range(24):
   r=np.random.default_rng(991601+k);x,t,H=augment(ref,r);states={'identity':x,'geometry':proj(x,H,3),'coupled':predict(model[0],x,H),'shuffled':predict(model[1],x,H)}
   states.update({f'{s}_plus_geometry':proj(states[s],H,3) for s in ['coupled','shuffled']});res={s:metrics(p,t,H) for s,p in states.items()};gs.append(res)
   perm=r.permutation(len(t));delta=abs(predict(model[0],x[perm],H)[np.argsort(perm)]-states['coupled']).max();pm=max(pm,float(delta))
   rows.append(dict(group=kk,k=k,noisy_sha=hashlib.sha256(serialize(x)).hexdigest(),measure=res))
  mu={s:{m:float(np.mean([g[s][m] for g in gs])) for m in gs[0][s]} for s in gs[0]}
  paired={s:{m:sum(g['coupled'][m]<g[s][m] for g in gs) for m in ['center_rmse','angle_rmse','true_violation_loss']} for s in ['geometry','identity','shuffled']}
  passed=all(mu['coupled'][m]<mu['shuffled'][m] for m in ['center_rmse','angle_rmse','true_violation_loss']) and all(mu['coupled']['true_violation_loss']<mu[s]['true_violation_loss'] for s in ['identity','geometry'])
  assert pm<1e-9;sumry[kk]=dict(real_extended_count=kk.isdigit(),n=len(ref),strict_restoration_admission=bool(passed),independent_clean_layouts=1,paired_noises=24,permutation_test=pm,mean=mu,paired_coupled_better=paired)
 # Strong positive with translated, reflected and rotated nested configuration plus two extra centers.
 x=iso(inp[inp.files[0]],4);th=.317;k=np.pi;ct,st=np.cos(th),np.sin(th);w=x.copy();w[:,:2]=x[:,:2]@np.array([[ct,st],[-st,ct]])+[3.1,-.72];w[:,2]+=th;w=np.r_[w,[[22,11,.12],[20,5,.24]]];u=arbitrary(inp[inp.files[0]],w);assert u[0]
 ctr=dict(positive_nested_reflection_rotation_translation_padded=u,holdout_mutual_rigid_clone=arbitrary(a[50],a[53]))
 exact={}
 for n in [50,53]:
  b=group(base/'s13.csv',n);exact[str(n)]=verify(b,n)
 (o/'eval.json').write_text(json.dumps(dict(metrics=sumry,gate=all(sumry[str(n)]['strict_restoration_admission'] for n in [50,53]),controls=ctr,reference_v20=exact,restored_legal_by_direct_geometry_count=sum(r['measure'][k]['largest_collision']<1e-9 and r['measure'][k]['largest_wall']<1e-9 for r in rows if r['group'].isdigit() for k in ['coupled','shuffled','identity','geometry','coupled_plus_geometry','shuffled_plus_geometry']),rows=rows),indent=2))
 for n in sumry:
  ss=sumry[n];print(n,ss['strict_restoration_admission'],[(s,*(round(m[a],6) for a in ['center_rmse','angle_rmse','true_violation_loss'])) for s,m in ss['mean'].items()])
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
