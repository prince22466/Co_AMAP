"""Reproduce the two existing first disk stages, verify frozen final CSVs, and check geometric chain bounds."""
from attempt import *
from scipy.spatial.distance import pdist
def check(src,out):
 R=json.loads((out/'preflight.json').read_text());rr=[]
 for k,r in enumerate(R):
  w=r['witness'];p=placed(src/f'witness_{w}.csv');xy=np.array([[*t['xy'],t['bearing']] for t in r['pair']]);z0=np.r_[p,xy];z0[:,:2]-=T/2;z=z0.copy()
  for j in [0,1]:
   d=z0[:369,:2]-z0[369+j,:2];rad=np.linalg.norm(d,axis=1);z[:369,:2]+=(.45*np.exp(-rad**2/9)/(rad+.06))[:,None]*d
  e=cKDTree(z0[:,:2]).query_pairs(4.,output_type='ndarray');e=np.ascontiguousarray(np.r_[e,np.c_[np.repeat(np.arange(n),4),np.tile(np.arange(n,n+4),n)]],dtype=np.int32);e=e[np.lexsort((e[:,1],e[:,0]))].copy()
  q,st=phase(z,z0,e,0.,350,np.ones(n,bool));# check stage replay matches recorded value/count
  joint=json.loads((out/'arm_1.json').read_text())[k];assert st==joint['stages'][0]
  sep=pdist(q[:,:2]).min();wl=T/2-.5-np.max(abs(q[:,:2]));square=calc(q,e,1.)[2]
  # Can we conservatively certify a nearby fixed-point disk packing within the same strict box? Test as integers rather than assume.
  # Translate to the positive orthant then use exact squared distances/wall comparisons in Python big integers.
  unit=10**11;A=np.rint((q[:,:2]+T/2)*unit).astype('int64').tolist();L=int(DD(str(T))*unit);D2=min((a[0]-b[0])**2+(a[1]-b[1])**2 for i,a in enumerate(A) for b in A[:i]);wall=min(min(*a,L-a[0],L-a[1]) for a in A)
  ic=(D2>=unit*unit and 2*wall>=unit)
  if ic:(out/f'disk_fixed_{w}.json').write_text(json.dumps(dict(units=unit,L=L,centers=A),separators=(',',':')))
  arms=[]
  for m in [0,1]:
   a=json.loads((out/f'arm_{m}.json').read_text())[k];fp=out/a['output'];bb=fp.read_bytes();ck=verify(bb,371);assert ck==a['v20'] and hashlib.sha256(bb).hexdigest()==a['sha'] and all(t['reason']=='ok' for t in ck.values());p=read(fp,[371])[371];ll=chain(p);assert max(ll)<float(a['legal_side'])+1e-8;arms.append(dict(mode=a['mode'],side=a['legal_side'],all_three_routes_accept=True,center_order_chain=ll,delta_vs_target=str(DD(a['legal_side'])-DD(str(T)))))
  rr.append(dict(source=w,float_disk_all_pair_min_dist=float(sep),float_disk_min_wall_margin=float(wl),fixed_point_disk_certificate=ic,fixed_point_disk_min_dist_sq_minus_unit_sq=str(D2-unit*unit),fixed_point_disk_double_min_wall_minus_unit=str(2*wall-unit),square_at_disk_xy_max_pair=float(square[0]),square_at_disk_xy_max_wall=float(square[1]),endpoints=arms))
 (out/'checks.json').write_text(json.dumps(rr,indent=2));print(rr)
if __name__=='__main__':check(*map(Path,sys.argv[1:3]))
