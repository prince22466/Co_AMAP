"""Freeze H1 and H2, calibrate selection only from already visible layout4 cal."""
import hashlib,json,argparse,datetime
from pathlib import Path
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
META='d447ff8dacd1599d6b28598a08a9f2c8aa55bed32072de8c8661ab63df1d1535'
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--H1',type=Path,required=True);a.add_argument('--H2',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--h2-verification',type=Path,required=True);a.add_argument('--prior-dir',type=Path,required=True);x=a.parse_args()
 assert not x.out.exists()
 here=Path(__file__).parent
 files={'H1':x.H1,'H2':x.H2};models={k:json.loads(p.read_text()) for k,p in files.items()}
 assert models['H1']['variant']=='H1' and models['H2']['variant']=='H2'
 assert models['H1']['calibration_plan']==models['H2']['calibration_plan']
 assert models['H1']['fit_plan']==models['H2']['fit_plan'][:len(models['H1']['fit_plan'])]
 assert len(models['H2']['fit_plan'])==len(models['H1']['fit_plan'])+4
 for k,m in models.items():
    assert m['approved_untouched_test_manifest_sha256']==META
    source=here/'H1-source' if k=='H1' else here
    for name,digest in m['source_hashes'].items():assert sha(source/name)==digest,(k,name)
 assert sha(x.h2_verification)=='bc05894caafb19a99d4e1dbcc91cd14a5d3b442bfa8b704ee83acd57586317f9'
 v=json.loads(x.h2_verification.read_text())
 assert v['manifest_sha256']==models['H2']['h2_manifest_sha256'] and v['complete'] and v['verified_fit_only'] and v['no_new_test_access'] and v['all_original_labels_and_timestamps_exact']
 assert set(q['id'] for q in v['all_case_receipts'])==set(q['id'] for q in models['H2']['fit_plan'][-4:])
 for q in v['all_case_receipts']:
    h=models['H2']['data_hashes'][q['id']]
    assert h['npz']==q['data_sha256'] and h['receipt']==q['receipt_sha256'] and h['group']==q['original_matched_group_id']
    assert h['exact_duplicate_matched_view']==q['exact_causal_feature_duplicate']
 if models['H2'].get('no_new_unique_observations'):
    assert v['total_changed_actions']==v['total_activated_events']==0 and all(q['exact_causal_feature_duplicate'] for q in v['all_case_receipts'])
    assert models['H2']['alias_of_H1_model_sha256']==sha(x.H1) and models['H1']['model']==models['H2']['model'] and models['H1']['calibration']==models['H2']['calibration']
 prior_freeze=x.prior_dir/'all-models-freeze-reviewed.json';prior_src=x.prior_dir/'occupancy_model.py'
 assert sha(prior_freeze)=='0a9649a7f23792e6efe8bbf537e9be2169a477187925a736586a9f36e5181e6a'
 assert sha(prior_src)==json.loads(prior_freeze.read_text())['source_hashes']['occupancy_model.py']
 prior_model=x.prior_dir/'final-augmented/model.json'
 assert sha(prior_model)==models['H1']['original_frozen_occupancy_prior_sha256']==models['H2']['original_frozen_occupancy_prior_sha256']
 def rank(k):
    t=models[k]['calibration_totals']['hazard']['0.9']
    # Select only on calibration: lowest false admitted at same primary
    # coverage; tie fewer false runs, shorter duration, then simpler H1.
    return t['false'],t['false_runs'],t['longest_false_run_ticks'],k!='H1'
 chosen=min(models,key=rank)
 out={'frozen_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'approved_untouched_test_manifest_sha256':META,
      'model_selection':'At primary matched 90% retained native proposals on layout4 calibration: fewer false admitted, then fewer runs, then shorter longest run, then H1; never test-select.',
      'selected_variant':chosen,'freeze_source_sha256':sha(__file__),'h2_fit_only_verification_sha256':sha(x.h2_verification),'h2_fit_only_verification':v,'original_occupancy_comparator':{'prior_freeze_sha256':sha(prior_freeze),'prior_model_sha256':sha(prior_model),'occupancy_model.py':sha(prior_src)},'evaluation_source_sha256':sha(here/'evaluate_hazard.py'),'evaluation_runtime_source_hashes':{k:sha(here/k) for k in ('fit_hazard.py','hazard_features.py')},'models':{k:{'sha256':sha(files[k]),'source_hashes':m['source_hashes'],'C':m['model']['C'],'calibration_totals':m['calibration_totals'],'calibrated_thresholds':m['calibration'],'data_hashes':m['data_hashes']} for k,m in models.items()},
      'fit_group_count':{'H1':len(set(x['id'] for x in models['H1']['fit_plan'])),'H2':len(set(x.get('original_matched_group_id',x['id']) for x in models['H2']['fit_plan']))},
      'note':'One later released test evaluation through exact frozen artifacts, no retraining or threshold changes.'}
 x.out.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'selected_variant':chosen,'sha256':sha(x.out),'models':{k:m['calibration_totals']['hazard']['0.9'] for k,m in models.items()}},indent=2))
if __name__=='__main__':main()
