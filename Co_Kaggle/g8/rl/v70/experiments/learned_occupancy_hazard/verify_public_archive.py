"""Verify recorded model, test and source evidence without reading any raw labels."""
from pathlib import Path
import hashlib,json,tarfile
W=Path(__file__).parent
def read(f):return json.loads((W/f).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest_obj(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
p=read('provenance.json');f=read('final-hazard-freeze.json');t=read('final-hazard-test.json');rel=read('receipts/test-release.json');seal=read('receipts/test-seal.json');v=read('receipts/h2-fit-verification.json');h1=read('H1/model.json');h2=read('H2/model.json');public=read('approved_new_test_manifest.portable.json')
for path,key in [('final-hazard-freeze.json','freeze_sha256'),('final-hazard-test.json','exact_result_sha256'),('H1/model.json','H1_model_sha256'),('H2/model.json','H2_model_sha256'),('receipts/test-release.json','test_release_sha256'),('receipts/test-seal.json','test_seal_sha256'),('receipts/h2-fit-verification.json','h2_verification_sha256'),('approved_new_test_manifest.portable.json','portable_manifest_sha256')]:assert sha(W/path)==p[key],path
assert public['original_executed_manifest_sha256']==p['original_executed_manifest_sha256']==f['approved_untouched_test_manifest_sha256']==rel['manifest_sha256']==seal['registered_manifest_sha256']==t['approved_manifest_sha256']
assert digest_obj(public['plans'])==p['canonical_plans_sha256']
assert t['freeze_sha256']==rel['model_freeze_receipt_sha256']==p['freeze_sha256'] and t['release_receipt_sha256']==p['test_release_sha256'] and rel['seal_receipt_sha256']==p['test_seal_sha256']
assert f['selected_variant']==rel['selected_frozen_variant']==t['selected_variant']=='H1'
assert h2['no_new_unique_observations'] and h2['alias_of_H1_model_sha256']==p['H1_model_sha256'] and h2['model']==h1['model'] and h2['calibration']==h1['calibration']
assert f['h2_fit_only_verification']==v and v['total_changed_actions']==v['total_activated_events']==0 and len(v['all_case_receipts'])==4 and all(q['exact_causal_feature_duplicate'] for q in v['all_case_receipts'])
for name,source in [('H1',W/'H1-source'),('H2',W)]:
 assert sha(W/name/'model.json')==f['models'][name]['sha256']==t['models'][name]['artifact_sha256']
 a=read(f'{name}/model.json');assert a['source_hashes']==f['models'][name]['source_hashes']
 for k,h in a['source_hashes'].items():
  if k=='approved_new_test_manifest.json':assert h==p['original_executed_manifest_sha256'] # path-sensitive original retained only as a digest
  else:assert sha(source/k)==h,k
assert sha(W/'evaluate_hazard.py')==f['evaluation_source_sha256'] and sha(W/'freeze_hazard.py')==f['freeze_source_sha256']
for k,h in f['evaluation_runtime_source_hashes'].items():assert sha(W/k)==h
m=t['models']['H1'];assert not m['primary_gate_30pct_and_run_safety'] and m['false_reduction_vs_strongest_test_baseline90'] is None
for a in m['matched_totals'].values():assert all(row['native_false']==row['false']==0 for row in a.values())
assert set(rel['cases'])==set(x['id'] for x in public['plans'])==set(x['id'] for x in seal['case_receipts'])
for x in seal['case_receipts']:assert rel['cases'][x['id']]=={k:x[k] for k in ('data_sha256','receipt_sha256')}
with tarfile.open(W/'h2-fit-text-portable.tar.gz') as a:
 names=a.getnames();assert all(not x.endswith('.npz') for x in names)
 def msha(n):return hashlib.sha256(a.extractfile('h2_train_only/'+n).read()).hexdigest()
 assert msha('manifest_h2.json')==p['original_h2_manifest_sha256']
 assert msha('verify_h2_fit_receipt.json')==p['h2_verification_sha256']
 for q in v['all_case_receipts']:
  assert msha(f"episodes/{q['id']}/receipt.json")==q['receipt_sha256'];assert msha(f"episodes/{q['id']}/config.gin")==q['actual_config_sha256']
assert not list(W.rglob('*.npz'))
print('Recorded freeze, H1/H2 identity, all four fit receipts, test release and aggregate outcome hashes verified. No raw second-test labels supplied or accessed.')
