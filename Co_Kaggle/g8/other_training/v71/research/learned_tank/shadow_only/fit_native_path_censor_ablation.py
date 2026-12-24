"""Approved read-only supplemental FIT diagnostic. No model fit or new simulation.
Preserve the preregistered conservative future-mutation-censor result.
Alternate surrogate fixes the *recorded selected native proposal* path even
through later actual issued-storage modifications. That future path was still
policy-conditioned on its actual thermal trajectory; it is NOT the truly
unmodified closed-loop counterfactual, cannot qualify utility/risk, and may
not be used for training or deployment. All other anchor/rate/horizon/actor-
replacement/censor semantics exactly match original source.
"""
import argparse,hashlib,inspect,json,os,sys
from pathlib import Path
import numpy as np
WARM=Path(os.environ["V71_TANK_RESEARCH_LOCAL"]).resolve()
sys.path.insert(0,str(WARM))
import tank_enriched_dataset as original
from tank_dataset import sha

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    train_lock=WARM/'enriched_fit_training_lock.json'
    collection_lock=WARM/'enriched_fit_source_lock.json'
    root=WARM/'enriched-fit-data'
    tlock=json.loads(train_lock.read_bytes());lock=json.loads(collection_lock.read_bytes())
    assert sha(collection_lock)==tlock['collection_lock_sha256']==original.LOCK_SHA
    assert tlock['calibration_accessed'] is False and tlock['independent_accessed'] is False
    assert tlock['fit_ids']==list(original.IDS)==lock['fit_ids']
    assert sha(root/'all_fit_verification.json')==tlock['all_fit_verification_sha256']
    assert sha(root/'label_support.json')==tlock['fit_label_support_sha256']
    source=inspect.getsource(original._candidate_scalar)
    old="if modified[j] or replaced[j]:\n            end_reason='future_storage_mutation_or_rollback';break"
    new="if replaced[j]:\n            end_reason='future_actor_rollback';break"
    assert source.count(old)==1
    edited=source.replace(old,new)
    # Copy function into a distinct namespace; original module, source,
    # strict labels and training lock remain untouched.
    scope=dict(original.__dict__);exec(compile(edited,'diagnostic_only_native_path','exec'),scope)
    alternate=scope['_candidate_scalar']
    rows=[]
    for ident in original.IDS:
        d=root/'episodes'/ident;pin=tlock['data_pins'][ident]
        assert sha(d/'data.npz')==pin['data_sha256'] and sha(d/'receipt.json')==pin['receipt_sha256']
        e=original.dataset_case(root,lock,ident,include_aux=True)
        with np.load(d/'data.npz',allow_pickle=False) as z:
            fields=('native_target_K','native_active','storage_modified','selected_actor_replaced',
                    'storage_reference_K','physical_tank_before_K','storage_rise_K_tick','storage_fall_K_tick')
            x={k:np.asarray(z[k]) for k in fields}
        for strict in e['aux_labels']:
            t=int(strict['t']);delta=float(strict['delta_K'])
            args=(t,delta,x['native_target_K'],x['native_active'],x['storage_modified'],x['selected_actor_replaced'],
                  x['storage_reference_K'][t],x['physical_tank_before_K'][t],
                  float(x['storage_rise_K_tick'][t]),float(x['storage_fall_K_tick'][t]),
                  x['storage_rise_K_tick'],x['storage_fall_K_tick'])
            same=original._candidate_scalar(*args)
            assert all(strict[k]==v for k,v in same.items())
            alt=alternate(*args);assert alt is not None
            if strict['coalesced']:
                assert alt==same,'a completed strict path must be unaffected'
            if strict['end_reason'] not in ('future_storage_mutation_or_rollback',):
                assert alt==same,'only future mutation censor differs'
            rows.append(dict(case=ident,spell=int(strict['spell']),delta_K=delta,t=t,
                strict=same,alternate=alt))
    def summarize(sub,key):
        get=lambda r:r[key]
        return dict(anchors=len(sub),groups=len({r['case'] for r in sub}),spells=len({(r['case'],r['spell']) for r in sub}),
            coalesced_anchors=sum(get(r)['coalesced'] for r in sub),
            coalesced_spells=len({(r['case'],r['spell']) for r in sub if get(r)['coalesced']}),
            coalesced_groups=len({r['case'] for r in sub if get(r)['coalesced']}),
            useful_complete_anchors=sum(get(r)['coalesced'] and get(r)['useful_fraction_observed']>original.EPS for r in sub),
            useful_complete_spells=len({(r['case'],r['spell']) for r in sub if get(r)['coalesced'] and get(r)['useful_fraction_observed']>original.EPS}),
            useful_complete_groups=len({r['case'] for r in sub if get(r)['coalesced'] and get(r)['useful_fraction_observed']>original.EPS}),
            active_gap_observed_anchors=sum(get(r)['active_gap_steps_observed']>0 for r in sub),
            active_gap_observed_spells=len({(r['case'],r['spell']) for r in sub if get(r)['active_gap_steps_observed']>0}),
            max_active_gap_ticks=max((get(r)['active_gap_steps_observed'] for r in sub),default=0),
            censor_reasons={k:sum(get(r)['end_reason']==k for r in sub) for k in sorted({get(r)['end_reason'] for r in sub})})
    table={}
    for delta in original.DELTAS_K:
        sub=[r for r in rows if r['delta_K']==delta]
        base=summarize(sub,'strict');alt=summarize(sub,'alternate')
        # Original published support counts verified here; not retroactively
        # weakened by the diagnostic variant.
        assert base['anchors']==81 and base['spells']==5 and base['groups']==4
        assert base['coalesced_anchors']==21 and base['coalesced_spells']==2 and base['useful_complete_anchors']==0
        table[str(delta)]={'conservative_prespecified':base,'alternate_recorded_native_path':alt,
            'previously_censored_now_complete':sum(not r['strict']['coalesced'] and r['alternate']['coalesced'] for r in sub),
            'new_useful_complete':sum(not (r['strict']['coalesced'] and r['strict']['useful_fraction_observed']>original.EPS) and r['alternate']['coalesced'] and r['alternate']['useful_fraction_observed']>original.EPS for r in sub),
            'new_useful_cases':sorted({r['case'] for r in sub if r['alternate']['coalesced'] and r['alternate']['useful_fraction_observed']>original.EPS})}
    result=dict(scope='Root-authorized read-only FIT diagnostic only. No training, risk expansion, deployment, CAL or independent evaluation. Native path recorded after mutation remains policy-conditioned on altered state, not actual unmodified closed-loop counterfactual.',
                delta_K=list(original.DELTAS_K),horizon_ticks=original.AUX_HORIZON,
                strict_source_sha256=sha(Path(original.__file__)),strict_function_sha256=hashlib.sha256(source.encode()).hexdigest(),
                ablated_function_sha256=hashlib.sha256(edited.encode()).hexdigest(),
                collection_lock_sha256=sha(collection_lock),fit_training_lock_sha256=sha(train_lock),
                original_support_sha256=tlock['fit_label_support_sha256'],data_pins=tlock['data_pins'],
                exact_censor_change='Do not censor future emitted storage modification alone; still censor actor rollback/replacement, changed/lost causal rate support and sequence/horizon. All initial anchor eligibility unchanged.',
                labels={str(d):table[str(d)] for d in original.DELTAS_K},trained_model=False,eligible_for_control=False)
    with a.out.open('x') as f:f.write(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(table,indent=2))
if __name__=='__main__':main()
