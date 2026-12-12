"""Re-audit the receipts without using the same scorer invocation as the optimizer."""
import argparse,csv,hashlib,io,json
from pathlib import Path
import numpy as np,pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle
HERE=Path(__file__).parent
def check(rows):
 s=io.StringIO();w=csv.writer(s,lineterminator='\n');w.writerow(('x','y','angle'));w.writerows(rows)
 data=s.getvalue()
 frames=[list(csv.DictReader(io.StringIO(data))),
   [{k:repr(float(v)) for k,v in x.items()} for x in csv.DictReader(io.StringIO(data))],
   list(csv.DictReader(io.StringIO(pd.read_csv(io.StringIO(data)).to_csv(index=False))))]
 ans=[]
 for stream in frames:
  checks=[dict(**r,square_id=str(i)) for i,r in enumerate(stream)]
  n,score,side,msg=evaluate_single_puzzle(len(stream),checks)
  if side is None:raise AssertionError(msg)
  ans.append(float(side))
 return ans
def main():
 ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('--receipts',type=Path,default=HERE);a=ap.parse_args();out={}
 for fn in ('control','planted','windowed','windowed_forced','n30','n30_forced','n30_warm'):
  file=a.receipts/(fn+'.json')
  if not file.exists(): continue
  payload=file.read_bytes();d=json.loads(payload);arm={}
  for r in d['records']:
   s=None
   if r['rows'] is not None:
    sides=check(r['rows']); assert np.array_equal(sides,np.array(r['routes'],float)),(fn,r,sides)
    s=max(sides);assert s==r['side']
   else: assert r['side'] is None
   arm.setdefault(r['arm'],[]).append((s,r))
  summary={}
  for z,rr in arm.items():
   nonempty=[(s,r) for s,r in rr if s is not None]
   side,champ=min(nonempty,key=lambda p:p[0]) if nonempty else (None,None)
   a_count=sum(r['defect_moves']>0 for _,r in rr)
   summary[z]=dict(trials=len(rr),legal=len(nonempty),pass_requested_target=sum(s is not None and s<(6. if d['n']==30 else 3.78) for s,r in rr),best_side=side,route_sides=champ['routes'] if champ else None,best_trial=champ['start_trial'] if champ else None,applications_of_defect_transport=sum(r['defect_moves'] for _,r in rr),trials_with_defect_transport=a_count,max_nfev=max(r['nfev'] for _,r in rr),max_donor_motion=max(r['max_old_center_change'] for _,r in rr),max_contact_changes=max(r['contact_edge_changes'] for _,r in rr))
  out[fn]=dict(n=d['n'],test_box=d['box'],source_receipt_sha256=hashlib.sha256(payload).hexdigest(),
     fixed_candidates_sampled=len(d['frozen_bearing_probes']),best_frozen_size_interval=d['frozen_bearing_probes'][0][1:3],arms=summary)
 a.out.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
