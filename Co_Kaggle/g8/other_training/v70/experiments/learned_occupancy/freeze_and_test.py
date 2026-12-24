"""One future-data evaluation of previously frozen stock/augmented artifacts.

freeze: writes a receipt containing model, code, threshold and manifest hashes.
test: after root explicitly approves release to the learner directory, checks
that receipt and evaluates both immutable models and their frozen comparators
once. It never fits or calibrates on the sealed test trajectory.
"""
import argparse,json,datetime,os
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from train import sha,write,plan_splits,load_episode,evaluate_model,full_metrics,persistence_baseline
from train_event import evaluate_event
HERE=Path(__file__).parent

def make_freeze(a):
    stock=json.loads(a.stock.read_text());aug=json.loads(a.augmented.read_text())
    assert not stock['pilot'] and not aug['pilot'] and not stock['augmentation'] and aug['augmentation']
    assert not stock.get('seasonal',False) and not aug.get('seasonal',False)
    plans=plan_splits(a.manifest,a.augmentation)
    assert stock['train_plan']==[x for x in plans['train'] if 'occupancy_assignment_override' not in x]
    assert aug['train_plan']==plans['train']
    assert stock['calibration_plan']==aug['calibration_plan']==plans['validation']
    models={'stock':(stock,a.stock),'augmented':(aug,a.augmented)}
    if a.expanded is not None:
        assert a.seasonal_manifest is not None
        exp=json.loads(a.expanded.read_text());assert not exp['pilot'] and exp['augmentation'] and exp['seasonal']
        expanded=plan_splits(a.manifest,a.augmentation,a.seasonal_manifest)
        assert exp['train_plan']==expanded['train'] and exp['calibration_plan']==plans['validation'] and expanded['holdout']==plans['holdout']
        models['expanded']=(exp,a.expanded)
    source={k:sha(HERE/k) for k in ('train.py','occupancy_model.py','features.py','spec.py','event_filter.py','train_event.py','freeze_and_test.py','controller_overlay.py','build_notebook.py')}
    for m,_ in models.values():
        for k,v in m['source_hashes'].items():assert source[k]==v,(k,'source changed after training')
        assert m['stock_manifest_sha256']==sha(a.manifest)
    if 'expanded' in models:assert models['expanded'][0]['seasonal_manifest_sha256']==sha(a.seasonal_manifest)
    def brief(m,path):
        params={}
        for k,x in m['models'].items():
            v={'threshold':x['threshold'],'native_intersection_threshold':x['native_intersection_threshold'],'coverage_threshold':x['coverage_threshold']}
            if k=='event':v.update(likelihood_strength=x['likelihood_strength'],future_direct_mix=x['future_direct_mix'])
            else:v.update(temperature_now=x['now']['temperature'],transition_mix=x['now']['transition_mix'],temperature_action=x['future']['temperature'],lagged_mix=x.get('lagged_mix',0.))
            params[k]=v
        return {'model_sha256':sha(path),'count_max':m['artifact_count_max'],'train_plan':m['train_plan'],
                'calibration_plan':m['calibration_plan'],'thresholds':params,
                'preferred_learned_family':m['preferred_learned_family'],
                'beats_schedule_and_persistence_calibration_coverage':m['beats_schedule_and_persistence_calibration_coverage'],
                'persistence_thresholds':{k:m['persistence'][k] for k in ('threshold','native_intersection_threshold','coverage_threshold')}}
    # Primary choice among variants with explicit cap1/2/3 support only.
    # No test access. If expanded is absent this is baseline-only freeze,
    # not release authority when the seasonal study is still in progress.
    candidate_variants=[k for k in ('augmented','expanded') if k in models]
    def selection(k):
        m=models[k][0];family=m['preferred_learned_family']
        return (m['calibration_retained_true_vacancies'][family],k=='expanded')
    chosen=max(candidate_variants,key=selection);chosen_model=models[chosen][0]
    result={'frozen_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'scope':'all three frozen once before single unseen layout7 Atlanta test' if 'expanded' in models else 'stock and augmented interim freeze only; seasonal-expanded pending',
            'model_selection':'Choose greater zero-observed-error calibrated native-intersection true-vacant coverage among augmented and expanded; ties prefer expanded. Stock is diagnostic capacity comparator. No test tuning.',
            'diagnostic_chosen_model':chosen,'diagnostic_family':chosen_model['preferred_learned_family'],
            'learned_advantage_on_calibration':chosen_model['beats_schedule_and_persistence_calibration_coverage'],
            **{k:brief(m,path) for k,(m,path) in models.items()},'source_hashes':source,
            'manifest_sha256':sha(a.manifest),'augmentation_manifest_sha256':sha(a.augmentation),
            'seasonal_manifest_sha256':sha(a.seasonal_manifest) if a.seasonal_manifest else None,
            'untouched_test_plan':plans['holdout']}
    assert not a.receipt.exists();write(a.receipt,result);print(json.dumps(result,indent=2))
def test(a):
    assert not a.out.exists(), 'Evaluation output exists; do not overwrite or retune'
    f=json.loads(a.receipt.read_text());assert f['manifest_sha256']==sha(a.manifest) and f['augmentation_manifest_sha256']==sha(a.augmentation)
    for k,v in f['source_hashes'].items():assert sha(HERE/k)==v,(k,'source mismatch after freeze')
    assert a.expanded and a.seasonal_manifest and 'expanded' in f,'Final three-model freeze required before heldout test'
    assert f['seasonal_manifest_sha256']==sha(a.seasonal_manifest)
    selected={'stock':a.stock,'augmented':a.augmented,'expanded':a.expanded}
    for k,p in selected.items():assert sha(p)==f[k]['model_sha256'],f'{k} model changed'
    plans=plan_splits(a.manifest,a.augmentation,a.seasonal_manifest)['holdout'];assert plans==f['untouched_test_plan']
    for p in plans:
        release=json.loads((a.data/'episodes'/p['id']/'release.json').read_text())
        assert release['model_freeze_receipt_sha256']==sha(a.receipt) and release['manifest_sha256']==sha(a.manifest)
    episodes=[load_episode(a.data,x) for x in plans]
    result={'model_freeze_receipt_sha256':sha(a.receipt),'models':{},'one_evaluation_no_refit':True,
            'test_scenarios':[x['scenario'] for x in plans],
            'test_hashes':{e['plan']['id']:{'npz':e['file_sha256'],'receipt':e['receipt_sha256']} for e in episodes}}
    for k,p in selected.items():
        m=json.loads(p.read_text());K=m['artifact_count_max'];r={}
        for feature,art in m['models'].items():
            if feature=='event':
                _,df,_=evaluate_model(m['models']['x'],episodes,'x',K);now,future,flags=evaluate_event(art,episodes,K,direct_future=df)
            else:now,future,flags=evaluate_model(art,episodes,feature,K)
            r[feature]=full_metrics(episodes,now,future,flags,art['threshold'],art['native_intersection_threshold'],K,art['coverage_threshold'])
        z=m['persistence'];now,action,flags=persistence_baseline(episodes,z['transition'],K)
        r['persistence']=full_metrics(episodes,now,action,flags,z['threshold'],z['native_intersection_threshold'],K,z['coverage_threshold'])
        result['models'][k]={'artifact_sha256':sha(p),'metrics':r}
    for k,p in selected.items():assert sha(p)==f[k]['model_sha256']
    write(a.out,result);print(json.dumps(result,indent=2))
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['freeze','test']);p.add_argument('--stock',type=Path,required=True);p.add_argument('--augmented',type=Path,required=True)
 p.add_argument('--manifest',type=Path,required=True);p.add_argument('--augmentation',type=Path,required=True);p.add_argument('--seasonal-manifest',type=Path);p.add_argument('--expanded',type=Path);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--data',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
 if a.mode=='freeze':make_freeze(a)
 else:
    assert a.data and a.out;test(a)
if __name__=='__main__':main()
