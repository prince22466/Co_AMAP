"""Recompute the admission decisions from frozen comparison diagnostics and verify control CSVs."""
from pathlib import Path
import sys,json,hashlib
from transfer_patch import verify
def decision(r):
 t=r['transitions'];assert len(t)==2;overlap=set.intersection(*[set(p['oblique_hist']) for p in t]);roles=sorted(k for k in overlap if all(p['oblique_hist'][k][1]>=2 and 100*p['oblique_hist'][k][1]>=65*p['oblique_hist'][k][0] for p in t));passed=len(roles)>=2
 for p in t:
  eligible=p['matched_RMS']<=.30 and p['known_old_fraction']>=.83 and p['jaccard']>=.72 and p['new_on_two_wall_fraction']>=.73
  real=p['old_moved_over_005']>=.05*p['n0'] or (p['new_tilt_count']>=3 and (p['lost_old']+p['new_old_old']>=6))
  assert len(p['matched_indices'])==p['n0'] and len(set(p['matched_indices']))==p['n0'] and set(p['matched_indices']).isdisjoint(p['new_indices']) and len(p['new_indices'])+p['n0']==p['n1']
  assert p['inherited_edges']==p['old_common']+p['lost_old'];assert p['oblique_old_new']==len(p['oblique_examples'])
  passed &= eligible and real and p['oblique_old_new']>=6
 return dict(passed=bool(passed),shared_roles=roles)
def main(o):
 r=json.loads((o/'gates.json').read_text());c=json.loads((o/'controls.json').read_text());assert len(r)==6
 for q in r+c:
  p=decision(q);old=q.get('gate',q);assert p['passed']==old['passed'] and p['shared_roles']==sorted(old['shared_roles'])
 assert not any(q['passed'] for q in r) and [q['gate']['passed'] for q in c]==[False,False,True];ck={}
 for b in sorted(o.glob('control_panel_*.csv')):
  B=b.read_bytes();n=int(b.stem.split('_')[-1]);v=verify(B,n);assert all(t['reason']=='ok' for t in v.values());ck[b.name]=dict(sha256=hashlib.sha256(B).hexdigest(),v20=v)
 out=dict(source_pairs_checked=sum(len(x['transitions']) for x in r),eligible_target_count=0,thresholds=dict(RMS=.30,confident=.83,jaccard=.72,frame_fraction=.73,changed_core_fraction=.05,cross_contacts=6,distinct_repeatable_roles=2,minimum_training_examples_per_role=2,minimum_role_rate=.65),true_shape_controls=ck)
 (o/'checks.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
