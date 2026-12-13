from post import *
def verify_run(src,out):
 p,R=load(src,out);N=len(p);plan=json.loads((out/'plan.json').read_text());A=[json.loads((out/f'arm_{k}.json').read_text()) for k in (0,1)];F=[json.loads((out/f'finish_{k}.json').read_text()) for k in (0,1)];inc=DD(plan['source_v20']['decimal']['side']);s=[]
 for k,z in enumerate(A):
  for a in z['rows']:
   i=a['i'];dt=np.array(a['steps']);ids=np.array(a['ids']);v=a['pair_preflight'];best=[]
   assert np.array_equal(np.sort(dt),np.sort(A[1-k]['rows'][i]['steps']))
   for j,e in enumerate(v):
    o,c=a['pair_ids'][j];axis=np.array(a['source_faces'][j]);dx=p[o,:2]-p[c,:2];phi=np.arctan2(axis[1],axis[0]);y=dt[2*j];w=dt[2*j+1];d=p[c,2]-phi;h=2e-5
    def fun(t):
     ang=phi+t*y;u=np.array([np.cos(ang),np.sin(ang)]);return float(dx@u-.5-half(d+t*(w-y)))
    g0,gp,gm=fun(0),fun(h),fun(-h);first=(gp-gm)/(2*h);g2=(fun(.018)+fun(-.018)-2*g0)/(.018**2);assert abs(first-e['linear'])<2e-9 and abs(g2/2-e['quadratic'])<5e-9
    assert abs(fun(1)-g0-e['actual_finite'])<2e-12
    best.append(dict(first_fd_error=abs(first-e['linear']),second_order_fd_error=abs(g2/2-e['quadratic']),individual_linear_terms=e['first_derivative_contributions'],normalized_linear_cancellation=e['normalized_cancellation']))
   s.append(dict(arm=k,i=i,terms=best))
   bb=(out/f'hard_{k}_{i}.csv').read_bytes();assert verify(bb,N)==a['v20']
  for f in F[k]['rows']:
   ix=f['i'];b=(out/f'final_{k}_{ix}.csv').read_bytes();ck=verify(b,N);assert ck==f['v20'] and hashlib.sha256(b).hexdigest()==f['sha']
   f['delta_vs_exact_S13']=str(DD(ck['decimal']['side'])-inc);f['material_offer']=all(DD(t['side'])<inc-DD('1e-9') for t in ck.values())
   q=read(out/f'final_{k}_{ix}.csv',[N])[N];ans=physics(p,q,A[k]['rows'][ix]);assert ans['new_count']==f['final_physics']['new_count']
 for f in plan['fixture']['arms']:
  assert verify((out/f"fixture_{f['name']}.csv").read_bytes(),4)==f['v20']
 summary=[]
 for k in (0,1):
  r=F[k]['rows'][F[k]['best'][1]];summary.append(dict(arm=k,best=F[k]['best'],delta_vs_exact_S13=r['delta_vs_exact_S13'],proper=r['material_offer'],raw_physics=r['raw_physics'],final_physics=r['final_physics'],sha=r['sha']))
 (out/'checks.json').write_text(json.dumps(dict(source=plan['source_v20'],candidate_replay='all eight hard and eight final CSVs verified on all three parse paths',condition_tests=s,summary=summary),indent=2));print([(r['arm'],r['best'],r['delta_vs_exact_S13']) for r in summary])
if __name__=='__main__':verify_run(*map(Path,sys.argv[1:3]))
