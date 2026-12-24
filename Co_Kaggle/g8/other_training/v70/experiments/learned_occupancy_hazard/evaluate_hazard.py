"""One authorized test of frozen H1/H2 hazard models; never trains or calibrates."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from fit_hazard import sha,write,episode,logits,evaluate,totals,RETENTION,APPROVED_TEST_SHA,PRIOR_SHA
def bootstrap(rows,baseline,fraction='0.9',B=2000):
    """Descriptive trajectory-level resampling, NOT IID room-tick inference."""
    h=np.array([r['matched'][fraction]['false'] for r in rows],int);b=np.array([r['matched'][fraction]['false'] for r in baseline],int)
    assert len(h)==len(b) and len(h)>0
    g=np.random.default_rng(974821);ix=g.integers(0,len(h),size=(B,len(h)))
    hb=h[ix].sum(axis=1);bb=b[ix].sum(axis=1);diff=bb-hb;valid=bb>0
    pct=100.*diff[valid]/bb[valid]
    return {'groups':len(h),'resamples':B,'false_tick_reduction_percentile_2_5_50_97_5':np.percentile(diff,[2.5,50,97.5]).tolist(),
            'relative_reduction_percentiles_if_baseline_positive':np.percentile(pct,[2.5,50,97.5]).tolist() if len(pct) else None,
            'fraction_bootstraps_with_positive_baseline':float(valid.mean()),'note':'Descriptive trajectory resampling; only 3 independently selected building/station groups, not a population-confidence claim.'}
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--H1',type=Path,required=True);a.add_argument('--H2',type=Path,required=True);a.add_argument('--freeze',type=Path,required=True);a.add_argument('--release-receipt',type=Path,required=True);a.add_argument('--released-root',type=Path,required=True);a.add_argument('--prior-dir',type=Path,required=True);a.add_argument('--out',type=Path,required=True);x=a.parse_args()
 assert not x.out.exists(),'one evaluation only'
 here=Path(__file__).parent;f=json.loads(x.freeze.read_text());release=json.loads(x.release_receipt.read_text())
 assert f['approved_untouched_test_manifest_sha256']==APPROVED_TEST_SHA and release['model_freeze_receipt_sha256']==sha(x.freeze) and release['manifest_sha256']==APPROVED_TEST_SHA
 assert f['evaluation_source_sha256']==sha(__file__) and f['evaluation_runtime_source_hashes']['fit_hazard.py']==sha(here/'fit_hazard.py') and f['evaluation_runtime_source_hashes']['hazard_features.py']==sha(here/'hazard_features.py')
 cmp=f['original_occupancy_comparator'];pri=x.prior_dir/'final-augmented/model.json';assert sha(pri)==PRIOR_SHA==cmp['prior_model_sha256'];assert sha(x.prior_dir/'all-models-freeze-reviewed.json')==cmp['prior_freeze_sha256'] and sha(x.prior_dir/'occupancy_model.py')==cmp['occupancy_model.py'];prior=json.loads(pri.read_text());sys.path.insert(0,str(x.prior_dir))
 paths={'H1':x.H1,'H2':x.H2};models={}
 for k,p in paths.items():
    assert sha(p)==f['models'][k]['sha256'];models[k]=json.loads(p.read_text())
    source=here/'H1-source' if k=='H1' else here
    for name,v in models[k]['source_hashes'].items():assert sha(source/name)==v
 manifest=here/'approved_new_test_manifest.json';assert sha(manifest)==APPROVED_TEST_SHA
 test_plans=json.loads(manifest.read_text())['plans'];assert len(test_plans)==3 and all(p['split']=='holdout2' for p in test_plans)
 # Receipt gates every exact released test data file. This is the first
 # evaluation-time opening of arrays; no outcomes were read during fit.
 assert set(release['cases'])==set(p['id'] for p in test_plans)
 for p in test_plans:
    d=x.released_root/'episodes'/p['id'];rr=release['cases'][p['id']]
    assert sha(d/'data.npz')==rr['data_sha256'] and sha(d/'receipt.json')==rr['receipt_sha256']
 episodes=[episode(x.released_root,p,prior,True) for p in test_plans]
 result={'scope':'single frozen test of separately preselected stock occupancy trajectories; no fit or threshold changes','freeze_sha256':sha(x.freeze),'release_receipt_sha256':sha(x.release_receipt),'approved_manifest_sha256':APPROVED_TEST_SHA,'selected_variant':f['selected_variant'],'test_cases':release['cases'],'models':{}}
 for k,m in models.items():
    if k=='H2' and m.get('no_new_unique_observations'):
        assert m['alias_of_H1_model_sha256']==sha(paths['H1']) and m['model']==models['H1']['model'] and m['calibration']==models['H1']['calibration']
        result['models']['H2']={**result['models']['H1'],'artifact_sha256':sha(paths['H2']),'exact_alias_of_H1':True}
        continue
    scores={'hazard':[logits(m['model'],e['X']) for e in episodes]}
    for b in episodes[0]['baselines']:scores[b]=[e['baselines'][b] for e in episodes]
    metrics={}
    for b,ss in scores.items():
        c=m['calibration'][b];metrics[b]=evaluate(ss,episodes,c['platt'],c['score_thresholds'])
    sums={b:{str(r):totals(z,fraction=str(r)) for r in RETENTION} for b,z in metrics.items()}
    strongest=min((b for b in sums if b!='hazard'),key=lambda b:(sums[b]['0.9']['false'],sums[b]['0.9']['false_runs'],sums[b]['0.9']['longest_false_run_ticks'],b))
    old=m['strongest_calibration_baseline_90'];h=sums['hazard']['0.9'];b=sums[strongest]['0.9']
    result['models'][k]={'artifact_sha256':sha(paths[k]),'per_trajectory':metrics,'matched_totals':sums,'strongest_predeclared_baseline_on_test90':strongest,
        'strongest_calibration_baseline_90':old,'false_reduction_vs_strongest_test_baseline90':1-h['false']/b['false'] if b['false']>0 else None,
        'primary_gate_30pct_and_run_safety':bool(b['false']>0 and h['false']<=.7*b['false'] and h['false_runs']<=b['false_runs'] and h['longest_false_run_ticks']<=b['longest_false_run_ticks']),
        'bootstrap_vs_strongest_calibration_baseline90':bootstrap(metrics['hazard'],metrics[old]),'bootstrap_vs_strongest_test_baseline90':bootstrap(metrics['hazard'],metrics[strongest])}
 for k,p in paths.items():assert sha(p)==f['models'][k]['sha256']
 write(x.out,result);print(json.dumps({k:{'selected':k==f['selected_variant'],'strongest_test90':m['strongest_predeclared_baseline_on_test90'],'primary_gate':m['primary_gate_30pct_and_run_safety'],'false_reduction':m['false_reduction_vs_strongest_test_baseline90'],'matched90':{z:s['0.9'] for z,s in m['matched_totals'].items()}} for k,m in result['models'].items()},indent=2))
if __name__=='__main__':main()
