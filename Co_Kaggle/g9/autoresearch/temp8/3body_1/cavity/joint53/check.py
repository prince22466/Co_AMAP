"""Recompute exact metric/transport and conservative finite graph upper from source & saved outputs."""
import csv,sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from experiment import js,fp,clique
from transfer_patch import group,verify
from packing import component
from exact_edges import proved
from proof import domain
from decimal import Decimal as D
def load(b):return np.array([[float(r[k]) for k in ('x','y','angle')] for r in csv.DictReader(b.decode().splitlines())])
def upper(p):
 n=len(p);i,j=cKDTree(p[:,:2]).query_pairs(1.415,output_type='ndarray').T;bad=proved(p,i,j);G=np.ones((n,n),dtype=bool);np.fill_diagonal(G,False);G[i[bad],j[bad]]=G[j[bad],i[bad]]=False
 ord=np.argsort(G.sum(1),kind='stable');W=[int.from_bytes(b.tobytes(),'little') for b in np.packbits(G[np.ix_(ord,ord)],axis=1,bitorder='little')]
 idx,hi,tim,nod=component(W,2.);return dict(pool=n,rationally_proved_pair_conflicts=int(sum(bad)),upper=hi,timeout=tim,nodes=nod,scope='upper on these exact decimal poses only; uncertain pairs left compatible')
def main(src,out):
 rows={}
 org={n:verify(group(src,n),n) for n in [51,52,53]}
 for file in sorted(out.glob('*.csv')):
  if file.name.endswith('_pool.csv'):continue
  b=file.read_bytes();p=load(b);n=len(p);r=verify(b,n);assert all(v['reason']=='ok' for v in r.values());rows[file.name]=dict(n=n,sha256=hashlib.sha256(b).hexdigest(),v20=r)
  if not file.name.startswith('fixture') and n in org:rows[file.name]['difference_vs_exact_original']=str(max(D(t['side']) for t in r.values())-D(org[n]['decimal']['side']))
 upperbounds={}
 for tag in ['guided','random']:
  d=np.load(out/(tag+'_states.npz'));upperbounds[tag]=upper(d['finite_pool'])
  assert upperbounds[tag]['upper']==9
 # Isolated fixture full square cannot be simply appended under any orientation or continuous translation.
 # Real donor check also runs in fixed registered box before ejection.
 intact={}
 for name,L in [('fixture_start.csv',5130000),('registered_52.csv',7822676)]:
  b=(out/name).read_bytes();p=load(b);zz,cc,m,*_=domain(fp(p),L,15000,24);s=int(sum(a.sum() for a in m));assert s==0;intact[name]=dict(box_integer=L,cell_width=15000,bearing_intervals=24,surviving_pose_cells=s)
 diffs={k:str(D(rows['random_hard53.csv']['v20'][k]['side'])-D(rows['guided_hard53.csv']['v20'][k]['side'])) for k in ['decimal','round_trip','default']}
 js(out/'checks.json',dict(random_minus_guided_by_parser=diffs,original=org,verified=rows,conservative_finite_pose_upper=upperbounds,unchanged_host_no_append=intact))
 print('own52',org[52]['decimal']['side'],'own53',org[53]['decimal']['side'], 'hard',[(k,v['difference_vs_exact_original']) for k,v in rows.items() if 'hard53' in k], 'all_arms_finite_upper',upperbounds)
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
