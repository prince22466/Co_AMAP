from bridge import *
from fractions import Fraction as F
from math import isqrt
def proof(rc):
 m=rc['n'];D=rc['rounded_normals_scale'];rows=rc['rows'];den=0;ws=0;V=[[] for i in range(m)];Ax=[[0,0] for i in range(m)]
 for w,i,j,x,y,f in rows:
  assert w>0;V[i].append((w,x,y))
  if j>=0:V[j].append((w,x,y));Ax[i][0]-=w*x;Ax[i][1]-=w*y;Ax[j][0]+=w*x;Ax[j][1]+=w*y;ws+=w*D
  else:Ax[i][0]+=f*w*x;Ax[i][1]+=f*w*y;den+=w*D*int(f>0)
 den-=sum(min(v,0) for z in Ax for v in z);assert den>0
 N=F(0);Q=10**16
 for ls in V:
  if ls:N+=min(F(sum(w*(abs(x*xx+y*yy)+abs(x*yy-y*xx)) for w,x,y in ls)*Q,2*(isqrt((xx**2+yy**2)*Q**2)+1)) for _,xx,yy in ls)
 rr=N/den;assert rr==F(rc['exact_lower_fraction']);return rr,F(ws,den)
def main(src,out):
 z=json.loads((out/'screen.json').read_text());rr=json.loads(gzip.decompress((out/'bounds.json.gz').read_bytes()));checked=[];bs=sample_groups(src/'s13.csv',N);incs={n:DD(verify(b,n)['decimal']['side']) for n,(b,p) in bs.items()}
 for old in rr:
  n=old['n'];r=old['rc'];val,sens=proof(r);goal=F(incs[n])-F(1,10000);# margin for rounded normals, active test dimensions <=20
  safe=val-sens*F(42,10**12);assert safe>goal
  b=(out/f"seed_{n}_{old['file']}.csv").read_bytes();ck=verify(b,n);assert all(t['reason']=='ok' for t in ck.values())
  checked.append(dict(n=n,file=old['file'],guarded_exact_floor=str(safe),guarded_float=float(safe),seed_all_3=True,goal=float(goal)))
 rc=json.loads((out/'common_certificate.json').read_text());v,sens=proof(rc);goal=F(incs[199])-F(1,10000);marg=F(2,10**8)+F(42,10**12);low=v-sens*marg;assert low>goal
 x=np.load(out/'bridge.npz');ij=x['ij'];ab=x['u0'];ab[x['useB']]=x['u1'][x['useB']];bb=~x['flex'];physical=[];support=set((r[1],r[2]) for r in rc['rows'] if r[2]>=0)
 for k in ['p','q']:
  dz=gaps(x[k],ij[bb],ab[bb]);assert dz.min()>=-2e-8-1e-12
  physical.append(dict(seed=k,minimum_common_signed_gap=float(dz.min()),common_hash=hashlib.sha256(ab[bb].tobytes()).hexdigest()))
 pair_ii=ij[x['flex']].tolist();assert not(support&set(map(tuple,pair_ii)))
 cs=json.loads((out/'bridge.json').read_text());ns=rc['active_tiles'];rec=dict(screen_proofs=checked,verified_screen_count=len(checked),common_proof=dict(rounding_and_per_pair_slack=float(marg),exact_guarded_floor=str(low),guarded_floor=float(low),strict_goal=float(goal),minimum_mandatory_pair_violation_to_reach_goal=float((v-goal)/sens),pair_rows=len(support),wall_rows=len(rc['rows'])-len(support),participating_tiles=ns,contradictionary_pairs_released_outright=pair_ii,hybrid_combinations=2**len(pair_ii),source_s13_s6_common_constraint_checks=physical))
 (out/'checks.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec['common_proof'],indent=2))
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
