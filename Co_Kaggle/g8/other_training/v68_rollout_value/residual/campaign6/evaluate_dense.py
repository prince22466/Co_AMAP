"""Fresh phase evaluation only: signed factual forecasts, paired rank and measured regret."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from feature_archive import pack,source_signature,ARRAYFILE
from dense_value import EPS,H,HEADS,digest,weights,groups,cell,predict,values,mae
from train_dense import (HERE,save,verify_panel,comparison_predictions,putcal,state_pick,
                        apply_guard,safety_pass,good)

def rank_report(rows, k, prediction, actual):
    """Report within-menu ordering including incumbent as a real zero anchor."""
    pred=np.asarray(prediction,float);actual=np.asarray(actual,float)
    counts={'correct':0,'wrong':0,'predicted_tie':0,'actual_tie':0}
    fractions=[]
    nontie=0
    for g in groups([r['state_id'] for r in rows]):
        p=np.r_[0.,pred[g]];a=np.r_[0.,actual[g]];wins=eligible=0
        for i,j in zip(*np.triu_indices(len(p),1)):
            d=p[i]-p[j];t=a[i]-a[j]
            if abs(t)<=EPS: counts['actual_tie']+=1;continue
            eligible+=1;nontie+=1
            if abs(d)<=EPS:counts['predicted_tie']+=1;wins+=.5
            elif (d>0)==(t>0):counts['correct']+=1;wins+=1.
            else:counts['wrong']+=1
        if eligible:fractions.append((rows[g[0]],wins/eligible))
    return dict(**counts,equal_state_accuracy_half_credit_ties=(float(weights([z[0] for z in fractions])@
                    np.array([z[1] for z in fractions])) if fractions else None))

def selection(rows,h,chosen):
    """An abstention has zero delta; menu oracle includes actual emitted V68."""
    k=H.index(h);by=[];details=[]
    for g in groups([r['state_id'] for r in rows]):
        pick=[i for i in g if chosen[i]]
        if len(pick)>1:raise ValueError('multiple actions within one native menu')
        ref=rows[g[0]];den=ref['den'][k]
        oracle=min([0.]+[float(rows[i]['y'][k].sum()/den) for i in g])
        dq=np.zeros(7);selected=None;safe=None;joint=None
        if pick:
            selected=rows[pick[0]];dq=np.array(selected['receipt']['outcome_'+h]['delta'])
            safe=safety_pass(selected['receipt']);joint=good(dq[:3],den)
        ir=ref['receipt']['outcome_'+h]['incumbent']
        for i in g:
            if not np.allclose(rows[i]['receipt']['outcome_'+h]['incumbent'],ir,rtol=0.,atol=EPS):
                raise ValueError('compared alternatives lack a common incumbent')
        per=dict(case=ref['case'],layout=ref['layout'],weather=ref['weather'],state_id=ref['state_id'],
                 candidate_index=(selected['candidate_index'] if selected else None),
                 absolute_components=dq[:3].tolist(),relative_components=(dq[:3]/den).tolist(),
                 absolute_total=float(dq[:3].sum()),relative_total=float(dq[:3].sum()/den),
                 raw_electric_kwh_delta=float(dq[3]),raw_gas_kwh_delta=float(dq[4]),
                 raw_electric_plus_gas_kwh_delta=float(dq[3:5].sum()),
                 cold_room_steps_delta=float(dq[5]),hot_room_steps_delta=float(dq[6]),
                 hindsight_best_valid_total=oracle,regret=float(dq[:3].sum()/den-oracle),
                 material_joint=joint,strict_full_and_opening_tail=safe)
        if selected:per['full_opening_room_safety']=selected['receipt']['safety']
        details.append(per);by.append(ref)
    w=weights(by)
    def avg(key):return float(w@np.asarray([r[key] for r in details]))
    def vec(key):return (w@np.asarray([r[key] for r in details])).tolist()
    return dict(states=len(details),switches=int(np.sum(chosen)),lower_total=sum(r['absolute_total']<-EPS for r in details),
                material_joint=sum(r['material_joint'] is True for r in details),
                strict_material_joint=sum(r['material_joint'] is True and r['strict_full_and_opening_tail'] is True for r in details),
                mean_relative_components=vec('relative_components'),mean_absolute_components=vec('absolute_components'),
                mean_absolute_total=avg('absolute_total'),mean_relative_total=avg('relative_total'),
                mean_normalized_regret=avg('regret'),mean_raw_electric_kwh_delta=avg('raw_electric_kwh_delta'),
                mean_raw_gas_kwh_delta=avg('raw_gas_kwh_delta'),mean_raw_kwh_delta=avg('raw_electric_plus_gas_kwh_delta'),
                cases=details)

def paired_report(rr,h,gate):
    if not rr:return dict(pairs=0,states=0)
    k=H.index(h);w=weights(rr);den=np.array([r['den'][k] for r in rr]);actual=np.stack([r['y'][k] for r in rr])
    actual_total=actual.sum(1);zero=np.zeros(len(rr));native_raw=np.array([r['native_delta'] for r in rr])
    components={'zero':np.zeros_like(actual),'factual_raw':np.array([r['raw'][k] for r in rr]),
                'factual_calibrated':np.array([r['cal'][k] for r in rr])}
    totals={n:q.sum(1) for n,q in components.items()}
    totals['native_calibrated']=np.array([r['native'][k] for r in rr])
    errors={n:dict(absolute_total=float(w@abs(p-actual_total)),
                   normalized_total=float(w@(abs(p-actual_total)/den))) for n,p in totals.items()}
    for n,q in components.items():
        errors[n]['absolute_components']=(w@abs(q-actual)).tolist()
        errors[n]['normalized_components']=(w@(abs(q-actual)/den[:,None])).tolist()
    scores=dict(emitted_v68=zero,raw_native=native_raw,factual_raw=totals['factual_raw'],
                factual_calibrated=totals['factual_calibrated'])
    mask={n:state_pick(rr,s,s<-EPS) for n,s in scores.items()}
    mask['frozen_guard']=apply_guard(rr,h,gate)
    joint=np.array([good(v,d) for v,d in zip(actual,den)])
    mask['hindsight_total']=state_pick(rr,actual_total,actual_total<-EPS)
    mask['hindsight_material_joint']=state_pick(rr,actual_total,joint)
    mask['hindsight_strict_material_joint']=state_pick(rr,actual_total,joint&np.array([safety_pass(r['receipt']) for r in rr]))
    return dict(pairs=len(rr),states=len(set(r['state_id'] for r in rr)),both_actions_supported=sum(r['supported'] for r in rr),
                observed_opening_count=sum(r['receipt']['next_opening'] is not None for r in rr),delta_mae=errors,
                paired_order={n:rank_report(rr,k,s,actual_total) for n,s in scores.items()},
                decisions={n:selection(rr,h,c) for n,c in mask.items()})

def factual_report(rows,yy,preds):
    return dict(cases=len({r['case'] for r in rows}),building_ticks=len({(r['case'],r['tick']) for r in rows}),
                normal_AHU_rows=len(rows),scores={k:dict(head_mae=mae(rows,yy,p),
                total_return_mae=mae(rows,values(yy),values(p))) for k,p in preds.items()})

def verify_freeze(model_path,phase_path):
    m=json.loads(model_path.read_text())
    phase=json.loads(phase_path.read_text())
    if phase.get('phase')!='holdout' or phase.get('frozen_model_sha256')!=digest(model_path):
        raise ValueError('blind collection not tied to this frozen model')
    for f,sha in m['implementation_sha256'].items():
        if digest(HERE/f)!=sha:raise ValueError('frozen implementation changed: '+f)
    if m['schema_sha256']!=digest(HERE/'schema.json') or m['protocol_sha256']!=digest(HERE/'MODEL_PROTOCOL.md'):
        raise ValueError('frozen schema/protocol mismatch')
    return m

def evaluate(path,model_path,phase_path,out):
    m=verify_freeze(model_path,phase_path)
    rows,x,y,pairs,s=verify_panel(path,'holdout')
    if set(m['selected_model']['fit_cases'])&{r['case'] for r in rows}:raise ValueError('blind/training case overlap')
    if out.exists():raise ValueError('refuses to overwrite a blind evaluation')
    models={**m['baselines'],'full_factual':m['selected_model']}
    pred={k:predict(v,x) for k,v in models.items()}
    rr=putcal(comparison_predictions(m['selected_model'],m['bank'],pairs),m['pair_calibration'])
    if pairs:
        a=np.array([r['xa'] for r in pairs]);b=np.array([r['xb'] for r in pairs])
        for k,param in m['baselines'].items():
            if not np.allclose(predict(param,a),predict(param,b),rtol=0.,atol=1e-14,equal_nan=True):
                raise ValueError(k+' leaked a candidate difference')
    cohorts={r['case']:r['cohort'] for r in csv.DictReader((HERE/'manifest.tsv').open(),delimiter='\t')}
    scopes={'all':sorted({r['case'] for r in rows})}
    for case in scopes['all']:scopes.setdefault(cohorts[case],[]).append(case)
    # Case-level factual results complement per-state paired safety readouts.
    scopes.update({'case:'+k:[k] for k in scopes['all']})
    sub={}
    for name,cases in scopes.items():
        ids=[i for i,r in enumerate(rows) if r['case'] in cases];ra=[rows[i] for i in ids]
        pr=[r for r in rr if r['case'] in cases]
        sub[name]=dict(factual=factual_report(ra,y[ids],{k:v[ids] for k,v in pred.items()}),
                       pairs={h:paired_report(pr,h,m['guard'][h]) for h in H})
    end=sub['all']['pairs']['end']
    acceptance={'full_paired_8640_step_deployment_gate_run':False,'production_decision':'retain unmodified V68'}
    if rr:
        gates=end['decisions']['frozen_guard'];actual=gates['cases']
        qualified={r['layout'] for r in actual if r['material_joint'] is True and r['strict_full_and_opening_tail'] is True
                   and r['layout'] not in m['selected_model']['fit_layouts']}
        changed=[r for r in actual if r['candidate_index'] is not None]
        before=end['decisions']['raw_native'];after=end['decisions']['factual_calibrated']
        acceptance.update(
            paired_end_calibrated_numeric_mae_better_than_native=(end['delta_mae']['factual_calibrated']['normalized_total']<end['delta_mae']['native_calibrated']['normalized_total']-EPS),
            paired_end_calibrated_mean_regret_better_than_native=(after['mean_normalized_regret']<before['mean_normalized_regret']-EPS),
            gated_strict_material_unseen_layouts=sorted(qualified),multiple_unseen_layouts=len(qualified)>=2,
            actual_frozen_switches=len(changed),gate_all_switches_strict_material=bool(changed and all(r['material_joint'] is True
                    and r['strict_full_and_opening_tail'] is True for r in changed)))
    rep=dict(model_sha256=digest(model_path),holdout_signatures={'factual.jsonl':source_signature(path),**{f:digest(path/f) for f in ('pairs.jsonl','summary.json')}},
             frozen_development_signatures=m['train_signatures'],component_order=['weighted_energy_cost','weighted_carbon','weighted_discomfort'],
             heads=HEADS,horizons=H,coverage=dict(verified_cases=len(s['cases']),actual_factual_rows=len(rows),
             actual_paired_alternatives=len(rr)),scope=sub,acceptance=acceptance,
             interpretation='Independent matched one-step changes followed by native feedback. Native rank is raw, native numeric error is training-scaled. All aggregate relative changes and regret use actual incumbent horizon total for measurement only; zero means native. Repeated focal AHU rows share building-wide targets. No full-episode performance claim.')
    archive_dir=out.parent/'holdout_features'
    if (path/'factual.jsonl').is_file() and not (archive_dir/ARRAYFILE).exists():
        pack(rows,x,y,path/'factual.jsonl',archive_dir)
    save(out,rep);print('evaluation written',out,rep['coverage'],flush=True)
    return rep

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--holdout-panel',type=Path,required=True)
    p.add_argument('--frozen',type=Path,required=True);p.add_argument('--phase',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();evaluate(a.holdout_panel,a.frozen,a.phase,a.out)
