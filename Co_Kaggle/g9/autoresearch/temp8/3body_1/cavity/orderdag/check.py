from pathlib import Path
import sys,json,hashlib
from decimal import Decimal as DD
from transfer_patch import verify,group
def main(src,o):
 ss=[json.loads((o/f'arm_{m}.json').read_text()) for m in [0,1,2]];p=json.loads((o/'proof.json').read_text());result={}
 for k,n in enumerate([11,18]):
  inc=verify(group(src,n),n);g=[r[k] for r in ss];assert all(z['n']==n and z['count']==32 for z in g);assert all([u['input'] for u in g[0]['records']]==[u['input'] for u in z['records']] and all(t['full_sweeps']==3072*4 for t in z['records']) for z in g)
  arm=[]
  for m,z in enumerate(g):
   bs=(o/f'best_{m}_{n}.csv').read_bytes();v=verify(bs,n);M=max(DD(t['side']) for t in v.values());assert all(t['reason']=='ok' for t in v.values());assert z['best'][0]==str(M);arm.append(dict(m=m,v20=v,sha256=hashlib.sha256(bs).hexdigest(),vs_owned=str(M-DD(inc['decimal']['side'])),median=z['median'],passes=z['success'],actual_order_changes_accepted=int(sum(t['different_orders_accepted'] for t in z['records']))))
  result[str(n)]=dict(original=inc,arms=arm,mutable_narrower_vs_fixed_and_resort=[sum(DD(w['side'])<DD(y['side']) for w,y in zip(g[1]['records'],g[j]['records']))for j in [0,2]])
 for k in range(3):
  b=(o/f'control_{k+1}.csv').read_bytes();assert verify(b,3)==p['planted'][k]['v20']
 sums=[sum(r['arms'][m]['passes'] for r in result.values()) for m in [0,1,2]];gate=all(r['arms'][1]['passes']>0 for r in result.values()) and sums[1]>max(sums[0],sums[2]);z=dict(controls=p['number_independent_random_all_pair_hull_controls'],max_oracle_distance=p['worst_center_vs_unpadded_independent_hull'],groups=result,calibration_gate=gate,real_offers=sum(DD(t['vs_owned'])<0 for r in result.values() for t in r['arms']));(o/'checks.json').write_text(json.dumps(z,indent=2));print(sums,gate,z['real_offers'])
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
