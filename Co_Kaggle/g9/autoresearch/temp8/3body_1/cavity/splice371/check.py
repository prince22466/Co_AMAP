"""Independent boolean-mask endpoint enumeration plus exact saved-byte verification."""
from go import *
def brute(p,T,eps):
 _,b,W,G=measure_cache(p,T,eps);dx=max(0.,W-T);dy=max(0.,G-T)
 xs=np.unique(np.clip(np.r_[0.,min(W,T),b[:,1]-eps,b[:,0]-dx+eps],0,min(W,T)))
 ys=np.unique(np.clip(np.r_[0.,min(G,T),b[:,3]-eps,b[:,2]-dy+eps],0,min(G,T)))
 yw=np.ones((len(ys),len(p)),bool) if not dy else (ys[:,None]>=b[:,3]-eps)|(ys[:,None]<=b[:,2]-dy+eps)
 common=stagger=0
 for s in xs:
  left=b[:,1]-eps<=s;right=(~left)&(b[:,0]-dx+eps>=s);l=yw[:,left].sum(1);r=yw[:,right].sum(1);common=max(common,int((l+r).max()));stagger=max(stagger,int(l.max()+r.max()))
 return common,stagger
def check(src,out):
 z=json.loads((out/'result.json').read_text());rr=json.loads((out/'case_counts.json').read_text())
 proof=fixture();p=np.array([(i+.5,j+.5,0.) for i in [0,1,3,4,5] for j in range(6) if j!=(1 if i<2 else 4)],float)
 assert brute(p,5.,0.)==(23,25)
 cases=sorted(rr,key=lambda v:v[4]-v[3],reverse=True)[:3];ps=read(src,set(r[0] for r in cases));c=[]
 for n,tr,k,a,b in cases:
  x,y=brute(rep(ps[n],tr),z['strict_test_side'],z['tolerance']);assert (x,y)==(a,b);c.append([n,tr,x,y])
 for i,r in enumerate(z['per_arm']):
  b=(out/f'witness_{i}.csv').read_bytes();assert hashlib.sha256(b).hexdigest()==r['hash'] and verify(b,r['n'])==r['v20']
 (out/'checks.json').write_text(json.dumps(dict(generated_grid_common_staggered=[23,25],direct_mask_native_agree=c,three_witnesses_reverified=True),indent=2))
if __name__=='__main__':check(*map(Path,sys.argv[1:3]))
