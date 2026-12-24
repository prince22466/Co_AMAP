"""Verify already-published aggregate evidence; optional fictional fixture only.
This tool never opens any simulator NPZ or external measured source labels.
"""
import argparse,gzip,hashlib,json,sys
from pathlib import Path
from summarize_result import summarize
W=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def same(p,k,prov):assert sha(p)==prov[k],p.name

def verify():
 p=read(W/'provenance.json');m=read(W/'replay_manifest.portable.json');f=read(W/'prelaunch_freeze.portable.json');r=read(W/'receipts/one_use_release.json');op=read(W/'receipts/complete_replay_metadata_verified.json')
 for name,key in [('replay_manifest.portable.json','portable_replay_manifest_sha256'),('prelaunch_freeze.portable.json','portable_prelaunch_freeze_sha256'),('receipts/one_use_release.json','one_use_release_sha256'),('receipts/complete_replay_metadata_verified.json','complete_opaque_metadata_sha256'),('robod_frozen_results.json.gz','compressed_result_sha256')]:same(W/name,key,p)
 assert hashlib.sha256(json.dumps(m['plans'],sort_keys=True,separators=(',',':')).encode()).hexdigest()==p['canonical_plans_sha256']
 assert m['original_executed_manifest_sha256']==p['original_replay_manifest_sha256']==r['manifest_sha256']==op['manifest_sha256']==f['replay_manifest_sha256']
 assert f['original_executed_prelaunch_freeze_sha256']==p['original_prelaunch_freeze_sha256']==r['prelaunch_freeze_sha256']==op['prelaunch_freeze_sha256']
 assert r['root_approved_single_evaluation'] is True and op['root_approved_single_evaluation'] is False and r['cases']==op['cases'] and len(r['cases'])==9
 assert set(r['cases'])==set(x['id'] for x in m['plans'])
 for x in m['plans']:assert r['cases'][x['id']]['config_sha256']==x['config_sha256']
 for name,d in p['runtime_source_sha256'].items():assert sha(W/name)==d,name
 assert sha(W/'evaluate_robod.py')==f['evaluator_sha256']==r['evaluator_sha256'] and sha(W/'metric_protocol.md')==f['metric_protocol_sha256']==r['metric_protocol_sha256']
 data=gzip.decompress((W/'robod_frozen_results.json.gz').read_bytes());assert hashlib.sha256(data).hexdigest()==p['original_result_sha256'];j=json.loads(data)
 assert j['manifest_sha256']==r['manifest_sha256'] and j['release_sha256']==p['one_use_release_sha256'] and j['prelaunch_freeze_sha256']==p['original_prelaunch_freeze_sha256'] and j['evaluator_sha256']==f['evaluator_sha256'] and j['metric_protocol_sha256']==f['metric_protocol_sha256']
 assert len(j['rows'])==9 and set(x['plan_id'] for x in j['rows'])==set(r['cases'])
 for x in j['rows']:
  a=r['cases'][x['plan_id']];assert x['digests']['data_sha256']==a['data_sha256'] and x['digests']['receipt_sha256']==a['receipt_sha256'] and x['digests']['native_context_sha256']==a['native_gate_context_sha256'];assert x['steps']==864 and x['rooms']==5 and x['hazard']['H2']['exact_alias_of_H1']
 assert summarize(j)==read(W/'summary.json')
 assert all(a['groups']==3 and a['room_ticks']==12960 and a['decisions']==2592 for a in j['per_arm'].values());assert set(j['per_arm'])=={'stock_occupancy','raw_count','presence_one'}
 assert not list(W.rglob('*.npz')) and not list(W.rglob('*.csv'))
 print('Exact aggregate digest, portable preregistration/provenance, all nine receipt/config/model/source pins and derived summary verified; no real labels read.')
 return p,m,f,j

def local_model_pins(prior,hazard,p,m,f,j):
 import evaluate_robod as E
 assert sha(prior/'all-models-freeze-reviewed.json')==j['count_frozen_receipt_sha256']==E.COUNT_FREEZE and sha(hazard/'final-hazard-freeze.json')==j['hazard_frozen_receipt_sha256']==E.HAZARD_FREEZE
 for k,d in E.COUNT_SOURCES.items(): assert sha(prior/k)==d
 for k,d in E.HAZARD_SOURCES.items(): assert sha(hazard/k)==d
 models={};hm={}
 for k,d in E.MODEL_PINS.items():q=prior/f'final-{k}'/'model.json';assert sha(q)==d==j['count_model_pins'][k];models[k]=read(q)
 for k,d in E.HAZARD_PINS.items():q=hazard/k/'model.json';assert sha(q)==d==j['hazard_model_pins'][k];hm[k]=read(q)
 assert hm['H2']['alias_of_H1_model_sha256']==E.HAZARD_PINS['H1'] and hm['H2']['model']==hm['H1']['model'] and hm['H2']['calibration']==hm['H1']['calibration']
 print('Local immutable model/source bundle pins verified.')
 return models,hm
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--prior-dir',type=Path);a.add_argument('--hazard-dir',type=Path);a.add_argument('--synthetic-fixture',action='store_true');x=a.parse_args();p,m,f,j=verify()
 if x.prior_dir or x.hazard_dir:
  assert x.prior_dir and x.hazard_dir;models,hm=local_model_pins(x.prior_dir,x.hazard_dir,p,m,f,j)
  if x.synthetic_fixture:
   # Only the fictional integration fixture needs the prevalidated portable
   # metadata; the exact original path-bearing manifest is NOT recreated. Its
   # inference code/weights and dummy fixture remain unchanged. No real data.
   import evaluate_robod as E,test_evaluate_robod as T
   from unittest.mock import patch
   with patch.object(E,'validate_inputs',return_value=(m,models,hm)):
    T.integration(W/'replay_manifest.portable.json',x.prior_dir,x.hazard_dir)
 else:assert not x.synthetic_fixture,'fixture requires frozen model bundles'
