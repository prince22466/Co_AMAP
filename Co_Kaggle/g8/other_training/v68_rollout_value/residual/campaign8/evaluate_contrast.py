"""One fixed fresh-panel 50-minute isolated evaluation; no fitting or threshold changes."""
import argparse,json
from pathlib import Path
import numpy as np
from contrast_model import HERE,EPS,digest,case_weights,actual,cell,load_prior,prediction,historical_prior,error,support
from panel import load_panel,manifest_rows
from train_contrast import groups,choose,strict_safe,material,guard_choices,write

def rank(rows,scores):
    counts=dict(correct=0,wrong=0,predicted_tie=0,measured_tie=0);val=[];ref=[]
    for g in groups(rows):
        p=np.r_[0.,scores[g]];a=np.r_[0.,[rows[i]['y'].sum() for i in g]];hit=nt=0
        for i,j in zip(*np.triu_indices(len(p),1)):
            t=a[i]-a[j];d=p[i]-p[j]
            if abs(t)<=EPS:counts['measured_tie']+=1;continue
            nt+=1
            if abs(d)<=EPS:counts['predicted_tie']+=1;hit+=.5
            elif (d>0)==(t>0):counts['correct']+=1;hit+=1.
            else:counts['wrong']+=1
        if nt:val.append(hit/nt);ref.append(rows[g[0]])
    return dict(**counts,equal_state_accuracy_half_credit=(float(case_weights(ref)@np.array(val)) if ref else None))

def selection(rows,picks):
    details=[];ref=[]
    for g in groups(rows):
        r=rows[g[0]];z=[i for i in g if picks[i]]
        if len(z)>1:raise ValueError('multiple selected actions')
        b=r['receipt']['outcome_10']['incumbent'];den=r['den']
        minloss=min(0.,*(sum(rows[i]['y']) for i in g))
        q=rows[z[0]] if z else None;dv=np.array(q['receipt']['outcome_10']['delta']) if q else np.zeros(7)
        safe=strict_safe(q) if q else None
        dt=float(sum(dv[:3]));rel=(dt/den if den>EPS else None);reg=dt-minloss
        row=dict(case=r['case'],layout=r['layout'],weather=r['weather'],state_id=r['state_id'],
                 candidate_index=(q['candidate_index'] if q else None),incumbent_index=r['incumbent_index'],
                 absolute_components=dv[:3].tolist(),relative_components=(dv[:3]/den).tolist() if den>EPS else None,
                 absolute_total=dt,relative_total=rel,absolute_regret=reg,relative_regret=(reg/den if den>EPS else None),
                 raw_electric_kwh_delta=float(dv[3]),raw_gas_kwh_delta=float(dv[4]),raw_kwh_delta=float(sum(dv[3:5])),
                 cold_room_steps_delta=float(dv[5]),hot_room_steps_delta=float(dv[6]),
                 material_joint=bool(q and material(q)),strict_room_safety=safe)
        if q:row['safety']=q['receipt']['safety']
        details.append(row);ref.append(r)
    w=case_weights(ref);v=np.array([r['relative_total'] is not None for r in details]);wr=case_weights([r for r,o in zip(ref,v) if o])
    def avg(k):return (w@np.array([r[k] for r in details])).tolist()
    def relavg(k):return (wr@np.array([r[k] for r,o in zip(details,v) if o])).tolist() if v.any() else None
    return dict(states=len(details),switches=int(sum(picks)),lower_total=sum(r['absolute_total']<-EPS for r in details),
                material_joint=sum(r['material_joint'] for r in details),
                strict_material_joint=sum(r['material_joint'] and r['strict_room_safety'] is True for r in details),
                strict_layouts=sorted({r['layout'] for r in details if r['material_joint'] and r['strict_room_safety'] is True}),
                mean_absolute_components=avg('absolute_components'),mean_absolute_total=avg('absolute_total'),
                mean_absolute_regret=avg('absolute_regret'),mean_raw_electric_kwh_delta=avg('raw_electric_kwh_delta'),
                mean_raw_gas_kwh_delta=avg('raw_gas_kwh_delta'),mean_raw_kwh_delta=avg('raw_kwh_delta'),
                mean_relative_components=relavg('relative_components'),mean_relative_total=relavg('relative_total'),
                mean_normalized_regret=relavg('relative_regret'),details=details)

def report(rows,m,prior):
    if not rows:return dict(pairs=0,states=0)
    y=actual(rows);zero=np.zeros_like(y);nat=np.array([r['nb']-r['na'] for r in rows]);v=nat*m['native_scale']
    raw,cal,inc=historical_prior(rows,prior);p=prediction(rows,m['selected'],prior);su=support(rows,m['bank'])
    scalar=dict(emitted_v68=zero.sum(1),raw_native=nat,C6_raw=raw.sum(1),C6_calibrated=cal.sum(1),learned=p.sum(1))
    errors=dict(zero=error(rows,y,zero),native_calibrated=error(rows,y.sum(1),v),C6_raw=error(rows,y,raw),
                C6_calibrated=error(rows,y,cal),learned=error(rows,y,p))
    masks={k:choose(rows,s) for k,s in scalar.items()}
    masks['frozen_guard']=guard_choices(rows,p,su,inc,m['guard'])
    truth=y.sum(1)
    masks['hindsight_total']=choose(rows,truth)
    masks['hindsight_material_joint']=choose(rows,truth,np.array([material(r) for r in rows]))
    masks['hindsight_strict_material_joint']=choose(rows,truth,np.array([material(r) and strict_safe(r) for r in rows]))
    return dict(pairs=len(rows),states=len(groups(rows)),support_both_endpoints=int(sum(su)),
                numeric_mae=errors,within_menu_rank={k:rank(rows,v) for k,v in scalar.items()},
                measured_selection={k:selection(rows,v) for k,v in masks.items()},
                predicted=[dict(case=r['case'],state_id=r['state_id'],candidate_index=r['candidate_index'],
                    actual=r['y'].tolist(),incumbent_total=r['den'],learned=q.tolist(),native_raw=float(n),
                    native_calibrated=float(vv),supported=bool(o),C6_raw=a.tolist(),C6_calibrated=b.tolist())
                    for r,q,n,vv,o,a,b in zip(rows,p,nat,v,su,raw,cal)])

def accept(scope):
    if not scope['pairs']:return dict(isolated_prediction_acceptance=False,reason='no paired alternatives evaluated')
    e=scope['numeric_mae'];ra=scope['within_menu_rank'];d=scope['measured_selection']
    g=e['learned'];cmp=[e[k] for k in ('zero','native_calibrated')]
    absolute=g['absolute_total']<min(r['absolute_total'] for r in cmp)-EPS
    norm=(g['normalized_total'] is not None and all(r['normalized_total'] is not None for r in cmp)
          and g['normalized_total']<min(r['normalized_total'] for r in cmp)-EPS)
    rank_ok=(ra['learned']['equal_state_accuracy_half_credit'] is not None and ra['raw_native']['equal_state_accuracy_half_credit'] is not None
             and ra['learned']['equal_state_accuracy_half_credit']>ra['raw_native']['equal_state_accuracy_half_credit']+EPS)
    regret=d['learned']['mean_absolute_regret']<d['raw_native']['mean_absolute_regret']-EPS
    return dict(absolute_total_mae_beats_both=absolute,normalized_total_mae_beats_both=norm,rank_better_than_native=rank_ok,
                actual_mean_absolute_regret_better_than_native=regret,isolated_prediction_acceptance=bool(absolute and norm and rank_ok and regret),
                deployed_guard_switches=d['frozen_guard']['switches'],guard_strict_material_layouts=d['frozen_guard']['strict_layouts'],
                production='retain V68; no full 8640-step or next-opening evaluation')

def evaluate(panel,model_path,phase_path,out):
    m=json.loads(model_path.read_text());prior=load_prior();ph=json.loads(phase_path.read_text())
    if ph.get('split')!='holdout' or ph.get('frozen_model_sha256')!=digest(model_path):raise ValueError('holdout not tied to freeze')
    if m['manifest_sha256']!=digest(HERE/'manifest.tsv') or m['source_hashes_sha256']!=digest(HERE/'source_hashes.json') or m['protocol_sha256']!=digest(HERE/'MODEL_PROTOCOL.md'):raise ValueError('frozen contract mismatch')
    for f,h in m['implementation_sha256'].items():
        if digest(HERE/f)!=h:raise ValueError('changed frozen implementation: '+f)
    if out.exists():raise ValueError('refuses to overwrite holdout report')
    rows,s=load_panel(panel,'holdout')
    if any(s.get(k)!=v for k,v in ph.items()):raise ValueError('canonical panel does not match frozen phase receipt')
    if set(m['fit_cases'])&{r['case'] for r in rows}:raise ValueError('fit/holdout overlap')
    historical_layouts=set(prior['selected_model']['fit_layouts']);historical_cities=set(prior['selected_model']['fit_cities'])
    known_l=set(m['fitted_layouts'])|historical_layouts;known_c=set(m['fitted_cities'])|historical_cities
    allcase={x['case']:x for x in manifest_rows('holdout')};cohorts={};scope={'all':list(allcase)}
    for c,v in allcase.items():
        l,w=v['scenario'].split('/');city=w.rsplit('_',1)[0]
        cohort=('known layout' if l in known_l else 'unseen layout')+', '+('known city' if city in known_c else 'unseen city')
        cohorts[c]=dict(manifest=v.get('cohort'),all_historical_fit=cohort)
        scope.setdefault(cohort,[]).append(c);scope['case:'+c]=[c]
    rep={}
    for k,cases in scope.items():
        rr=[r for r in rows if r['case'] in cases];rep[k]=report(rr,m,prior)
        rep[k]['verified_cases']=cases;rep[k]['zero_pair_cases']=[c for c in cases if not any(r['case']==c for r in rr)]
    d=dict(model_sha256=digest(model_path),phase_sha256=digest(phase_path),
           holdout_sources={k:digest(panel/k) for k in ('summary.json','pairs.jsonl')},cohorts=cohorts,scope=rep,
           acceptance=accept(rep['all']),note='Source-equal at case/state/alternative among eligible paired menus; zero-pair cases separately reported. All labels actual 50-minute paired first-action consequences. Not a next-day or repeated-policy claim.')
    write(out,d);print('wrote',out,d['acceptance'],flush=True)
    return d

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--holdout-panel',type=Path,required=True)
    p.add_argument('--frozen',type=Path,required=True);p.add_argument('--phase',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();evaluate(a.holdout_panel,a.frozen,a.phase,a.out)
