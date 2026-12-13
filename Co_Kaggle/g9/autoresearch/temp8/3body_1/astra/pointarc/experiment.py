from point import *
from fractions import Fraction as F
from physical import relax,finish
def micro():
 # All three unit disks fit. Center #0 sees directions (1,0) and (-3/5,4/5),
 # each at 1.01. Folded angle difference has cosine 4/5; cos(2δ)>4/5.
 r=F(101,100);co=2/r**2-1;assert co>F(4,5);w=np.array([[2.,2.],[3.01,2.],[2-.606,2+.808]]);bad=arcs(w,5)[0]['intervals'];assert not bad
 # nearby changed neighbor direction empties the contradiction; true mixed
 # square poses known independently, not available in cold search.
 P=np.array([[2.,2.],[3.01,2.],[2.,3.01]]);a=np.array([.008,-.006,.004]);zs=arcs(P,5)
 assert all(any(l-1e-12<=t%Q<=h+1e-12 for l,h in z['intervals'])for z,t in zip(zs,a))
 minsep=min(float(geom([P[i],P[j]],[[a[i]],[a[j]]])[0,0])for i in range(3)for j in range(i));assert minsep>.001
 # Analytic branch versus independent closest point on an oriented unit square.
 maxdiff=0
 for d in np.linspace(1.0001,1.30,81):
  v=delta(np.array([d]))[0][0];theta=np.linspace(0,D,2001);d2=np.maximum(abs(d*np.cos(theta))-.5,0)**2+np.maximum(abs(d*np.sin(theta))-.5,0)**2;maxdiff=max(maxdiff,abs(v-theta[d2>=.25-1e-14][-1]))
 assert maxdiff<D/2000+1e-12
 rng=np.random.default_rng(998);P2=cold(12,4,91)+rng.normal(0,.01,(12,2));z=P2.ravel();dire=rng.normal(size=len(z));dire/=np.linalg.norm(dire);e,g=fn(z,12,4,.09);h=1e-7;err=abs((fn(z+h*dire,12,4,.09)[0]-fn(z-h*dire,12,4,.09)[0])/(2*h)-dire@g);assert err<2e-6
 return P,a,dict(cos_twice_aperture=str(co),cos_folded_neighbor_angle='4/5',bad_central_interval_count=len(bad),positive_mixed_min_SAT=minsep,max_grid_reference_aperture_error=maxdiff,gradient_direction_error=err)
def search(n,L,seed,arm):
 p=cold(n,L,seed);tr=[]
 for lam in [0.,.04,.10,.24]:
  k=lam if arm=='arc'else 0;res=minimize(lambda x:fn(x,n,L,k),p.ravel(),jac=True,method='L-BFGS-B',bounds=[(.499,L-.499)]*(2*n),options={'maxiter':85,'ftol':1e-13,'gtol':3e-8});p=res.x.reshape(n,2);tr.append((int(res.nfev),float(res.fun)))
 ss=arcs(p,L);ea,t,k=decode(p,L,ss);q=np.c_[p,ea];w=relax(q,L,None,iterations=160);sol=finish(w,None,L+2.);assert sol is not None
 s,z=sol;return z,dict(seed=seed,n=n,arm=arm,true_side=s,empties=sum(not d['intervals']for d in ss),decoded_slack=t,dfs_nodes=k,center_trace=tr,points=p.tolist(),angles=ea.tolist())
if __name__=='__main__':
 n=int(sys.argv[1]);L=float(sys.argv[2]);dd=Path(f'n{n}');dd.mkdir(exist_ok=True);data=[];p,a,z=micro();print(z,flush=True);np.savetxt('control3.csv',np.c_[p,a],fmt='%.17g',delimiter=',',header='x,y,angle',comments='')
 for seed in range(5101,5113):
  for arm in ['disk','arc']:
   p,z=search(n,L,seed,arm);data.append(z);np.savetxt(dd/f'{arm}_{seed}.csv',p,fmt='%.17g',delimiter=',',header='x,y,angle',comments='')
  print(n,seed,[(r['arm'],r['empties'],r['decoded_slack'],round(r['true_side'],6))for r in data[-2:]],flush=True)
 (dd/'traces.json').write_text(json.dumps(data))
