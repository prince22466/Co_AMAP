from pathlib import Path
import sys,json,hashlib,statistics
from decimal import Decimal as DD
from transfer_patch import verify,group
def main(src,o):
 sha=lambda b:hashlib.sha256(b).hexdigest();raw=group(src,11);S=verify(raw,11);I=DD(S['decimal']['side']);a,b=[json.loads((o/f'arm_{m}.json').read_text()) for m in [0,1]];f=json.loads((o/'fixture.json').read_text());assert len(a['rows'])==len(b['rows'])==24 and [r['input'] for r in a['rows']]==[r['input'] for r in b['rows']]
 assert f['random_mismatches']==0 and f['random_hits']>=30 and f['guided_third_angle_delta']>.08 and f['control_third_angle_delta']==0
 arms=[]
 for m,x in enumerate([a,b]):
  r=x['rows'];assert x['calibration_success']==sum(DD(t['v20_worst'])<=DD('3.92') for t in r) and all(t['queries']==32768 for t in r);bs=(o/f'best_{m}.csv').read_bytes();v=verify(bs,11);assert all(t['reason']=='ok' for t in v.values());z=max(DD(t['side']) for t in v.values());assert str(z)==x['best'][0] and z==min(DD(t['v20_worst']) for t in r)
  fields=['queries','pair_hits','wall_hits','handoffs','consecutive_nontrivial_handoffs','enclosure_rejections','guarded_accepted_arcs','moves_gt_1e_4rad','enclosure_intervals'];arms.append(dict(mode=m,best_sha256=sha(bs),best_v20=v,vs_S13=str(z-I),median=x['median'],success=x['calibration_success'],sums={k:sum(t[k] for t in r) for k in fields},deepest=max(t['maximum_bisection_depth'] for t in r)))
 j=dict(n=11,strict_target='3.92',owned_sha256=sha(raw),owned_v20=S,arms=arms,handed_better=sum(DD(i['v20_worst'])<DD(j['v20_worst']) for i,j in zip(b['rows'],a['rows'])),cold_gate=b['calibration_success']>0 and b['calibration_success']>a['calibration_success'],fixture_random_cases=f['random_valid'],fixture_random_hits=f['random_hits'],fixture_peak_depth=max(s['analytic'][5] for s in f['planted']))
 (o/'checks.json').write_text(json.dumps(j,indent=2));print(j['cold_gate'],[q['best_v20']['decimal']['side'] for q in arms])
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
