"""Preregister fixed exploratory source/data/role, verify causal alignment on train6 only."""
import argparse,json,hashlib
from pathlib import Path
from tank_dataset import metadata_lock,read_episode,support,sha,write_json
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--train-view',type=Path,required=True);p.add_argument('--notebook',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert not a.out.exists();a.out.mkdir()
 d=metadata_lock(a.data_root,a.train_view,a.notebook)
 fit=[]
 for q in d['pins']:
    if q['role']=='fit':fit.append(support(read_episode(a.data_root,q)))
 # No calibration or reserved raw NPZ loaded in this support audit.
 x=dict(scope='FIT-only label support and censoring audit; calibration bytes verified metadata only; transfer held sealed, no learning or calibration',episodes=fit)
 write_json(a.out/'fit_support.json',x)
 d['fit_support_sha256']=sha(a.out/'fit_support.json')
 here=Path(__file__).resolve().parent
 d['sources']={k:sha(here/k) for k in ('tank_features.py','tank_dataset.py','prepare_tank_lock.py','tank_survival.py','train_tank_survival.py')}
 d['selection_protocol']='One regularized pooled interval logistic main hazard; clock/weather logistic comparator and explicitly reconstructed native-like recurrence comparator; leave-one-climate-out training-only diagnostic; no architecture/threshold search by CAL. Calibration once on exploratory tr07-09 after frozen FIT. Do not inspect transfer validation. Requested cumulative commanded normalized valve-flow-hours proxy if supported; no useful actual kWh label. Precharge/retention auxiliary only support audit, abstain if fewer than adequate independent episodes.'
 write_json(a.out/'data_source_lock.json',d)
 print('lock SHA',sha(a.out/'data_source_lock.json'));print('FIT support SHA',d['fit_support_sha256'])
 for e in fit:print(e['id'],e['valid_features'],e['active_ticks'],e['idle_anchors'],e['independent_idle_to_active_starts'],e['precharge_distinct_events'])
