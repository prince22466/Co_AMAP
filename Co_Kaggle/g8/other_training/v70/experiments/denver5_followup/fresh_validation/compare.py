"""Aggregate completed equal-weight stock episodes. Refuse mismatched evidence or partial blind runs."""
import argparse, csv, gzip, hashlib, json, math
from pathlib import Path
from statistics import mean
HERE=Path(__file__).resolve().parent
PINS={67:"c78c2e8ae22bc625767cd1ec65b79dff7f4de826efa63d8aa9f43ff2d09615ad",68:"88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e"}
N=8640
def check(ok,msg):
    if not ok: raise ValueError(msg)
def paired(a,b):
    keys=('scenario','phase','steps','full_episode','start','end','terminated','truncated','panel_sha256','bench_sha256','simulator_source_tree_sha256','input_sha256','versions','occupancy_and_time_sha256','opening_hour_windows')
    for key in keys: check(a[key]==b[key],f"unpaired {key}: {a['scenario']}")
    for period in ('all','opening_hour'):
        check(a['room_safety'][period]['occupied_room_steps']==b['room_safety'][period]['occupied_room_steps'],f'unpaired occupied-room count: {period}')
def comp(a,b):
    """a=reference, b=candidate. Percent is ratio of equal-scenario averages, not average ratios."""
    paired(a,b)
    d=dict(delta_loss=b['loss']-a['loss'], relative_loss_reduction=(1-b['loss']/a['loss']) if a['loss']>0 else None)
    for k in ('energy','carbon','comfort','total_raw_kwh'): d['delta_'+k]=b[k]-a[k]
    d['room_deltas']={p:{k:b['room_safety'][p][k]-a['room_safety'][p][k] for k in ('cold','hot','worst_cold_K','worst_hot_K')} for p in ('all','opening_hour')}
    d['room_safe']=all(x<=0. for period in d['room_deltas'].values() for x in period.values())
    room_peak_delta={}
    for period,key in (('all','by_room'),('opening_hour','by_room_opening_hour')):
        x,y=a[key],b[key]; check(set(x)==set(y),f'unpaired room IDs {period}')
        per={}
        for room in sorted(x):
            z,q=x[room],y[room]
            check(len(z)==len(q)==5 and z[0]==q[0],f'unpaired room occupancy {room}')
            per[room]={'delta_cold_count':q[1]-z[1],'delta_hot_count':q[2]-z[2],
                       'delta_worst_cold_K':q[3]-z[3],'delta_worst_hot_K':q[4]-z[4],
                       'stock_peak_times':a['per_room_peak_first_timestamp'][period][room],
                       'candidate_peak_times':b['per_room_peak_first_timestamp'][period][room]}
        room_peak_delta[period]=per
    d['room_peak_deltas']=room_peak_delta
    d['room_specific_peaks_no_worse']=all(v['delta_worst_cold_K']<=0 and v['delta_worst_hot_K']<=0 for per in room_peak_delta.values() for v in per.values())
    return d
def validate_row(r):
    check(0<r['steps']<=N and (r['steps']==N)==r['full_episode'],'invalid horizon')
    check(r['loss']>=0 and math.isclose(r['loss'],sum(r[k] for k in ('energy','carbon','comfort')),rel_tol=1e-7,abs_tol=1e-8),'bad decomposition')
    check(r['phase'] in ('dev','holdout','stress') and r['version'] in (67,68,70),'bad identity')
    if r['version'] in PINS: check(r['source_sha256']==PINS[r['version']],'incorrect baseline source')
def summarize(rows,phase,panel=None):
    if panel is None: panel=json.loads((HERE/'panel.json').read_text())
    observed={}; variants=set()
    for r in rows:
        validate_row(r);case=r['scenario'];v=r['version']
        check(r['phase']==phase and case in panel[phase],f'case not admitted: {case}')
        check((case,v) not in observed,'duplicate receipt'); observed[case,v]=r
        if v==70: variants.add(r['source_sha256'])
    check(len(variants)==1,'need exactly one frozen V70 variant')
    caselist=[c for c in panel[phase] if (c,70) in observed]
    check(bool(caselist),'no candidate results')
    # Stable case order, no selectively dropping missing comparators. A blind claim needs the complete panel.
    check({c for c,v in observed}==set(caselist),'candidate missing on some measured baseline cases')
    same_steps=len({r['steps'] for r in rows})==1; check(same_steps,'do not average different episode horizons')
    if phase in ('holdout','stress'): check(caselist==panel[phase] and all(r['full_episode'] for r in rows),'partial holdout panel')
    full=bool(caselist==panel[phase] and all(r['full_episode'] for r in rows))
    rr={}; outputs={}; version_means={}
    for c in caselist:
        x=observed[c,70];y=observed[c,68];z=observed.get((c,67))
        if z is None:
            sh=y.get('shadow_67') or {}
            check(sh.get('all_steps_exact') is True and sh.get('notebook_sha256')==PINS[67] and sh.get('first_mismatch_zero_based') is None,'separate V67 rollout required')
            z={**y,'source_sha256':PINS[67],'version':67}
        rr[c]={67:z,68:y,70:x}
        outputs[c]={'vs67':comp(z,x),'vs68':comp(y,x)}
    for v in (67,68,70): version_means[str(v)]={k:mean(rr[c][v][k] for c in caselist) for k in ('loss','energy','carbon','comfort','total_raw_kwh')}
    v70=version_means['70']; comps={}
    for v in (67,68):
        base=version_means[str(v)]; d={f'delta_{k}':v70[k]-base[k] for k in v70}
        ratio=1-v70['loss']/base['loss'] if base['loss']>0 else None
        comp_rows=[outputs[c][f'vs{v}'] for c in caselist]
        checks={'paired_loss_10pct':base['loss']>0 and v70['loss']<=0.9*base['loss'],'energy_cost_lower':d['delta_energy']<0,'carbon_lower':d['delta_carbon']<0,'discomfort_no_higher':d['delta_comfort']<=0,'each_case_discomfort_no_higher':all(r['delta_comfort']<=0 for r in comp_rows),'room_safety_all_cases':all(r['room_safe'] for r in comp_rows)}
        if phase=='stress':
            del checks['paired_loss_10pct'];del checks['energy_cost_lower'];del checks['carbon_lower']
            checks.update(loss_no_higher=d['delta_loss']<=0.,energy_cost_no_higher=d['delta_energy']<=0.,carbon_no_higher=d['delta_carbon']<=0.)
        stronger=all(r['room_specific_peaks_no_worse'] for r in comp_rows)
        comps[f'vs{v}']={**d,'relative_loss_reduction':ratio,'checks':checks,'passes_evaluated_set':all(checks.values()),'passes_stronger_room_specific_peak_gate':stronger}
    sensitivity={}
    # These are descriptive robustness checks, not confidence intervals. Four public
    # cells from two layouts and two stations are not four independent new sites.
    if all('/' in c for c in caselist):
        for label,key in [('layout',lambda c:c.split('/')[0]),('station',lambda c:c.split('/')[1].rsplit('_',1)[0])]:
            for group in sorted({key(c) for c in caselist}):
                kept=[c for c in caselist if key(c)!=group]
                if kept:
                    by_baseline={}
                    for v in (67,68):
                        base=mean(rr[c][v]['loss'] for c in kept)
                        by_baseline['vs'+str(v)]=1-mean(rr[c][70]['loss'] for c in kept)/base if base>0 else None
                    sensitivity[f'excluding_{label}_{group}']=by_baseline
    return {'phase':phase,'cases':caselist,'elapsed_steps_per_episode':rows[0]['steps'],'complete_locked_panel':full,'v70_sha256':next(iter(variants)),'scope':'Local public simulator only, no hidden competition score.','case_metrics':{c:{str(v):{k:rr[c][v][k] for k in ('loss','energy','carbon','comfort','total_raw_kwh','source_sha256')} for v in (67,68,70)} for c in caselist},'case_deltas':outputs,'equal_case_means':version_means,'target_ceiling_for_this_panel':0.9*min(version_means['67']['loss'],version_means['68']['loss']),'aggregate':comps,'leave_one_group_out_relative_loss_reduction':sensitivity,'passes_local_holdout_target':full and phase=='holdout' and all(v['passes_evaluated_set'] for v in comps.values()),'passes_separate_stress':full and phase=='stress' and all(v['passes_evaluated_set'] and v['passes_stronger_room_specific_peak_gate'] for v in comps.values()),'passes_stronger_per_room_peak_gate':full and all(v['passes_stronger_room_specific_peak_gate'] for v in comps.values())}
def changed_actions(a,b):
    with gzip.open(a,'rt') as fa,gzip.open(b,'rt') as fb:
        n=changed=0;first=None
        for x,y in zip(csv.DictReader(fa),csv.DictReader(fb),strict=True):
            check(x['step']==y['step'] and x['utc_end']==y['utc_end'] and int(x['step'])==n,'trace steps not aligned')
            if x['action_sha256']!=y['action_sha256']:
                changed+=1
                if first is None:first=n
            n+=1
    return {'steps':n,'changed':changed,'first_changed_zero_based':first}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',required=True,choices=('dev','holdout','stress'));p.add_argument('--out',required=True,type=Path);p.add_argument('receipts',nargs='+',type=Path);a=p.parse_args()
    rows=[json.loads(i.read_text()) for i in a.receipts]; result=summarize(rows,a.phase)
    from audit import audit
    from room_audit import audit_room
    from service_compare import compare_service
    result['independent_trace_audits']={f"{r['scenario']} V{r['version']}":{**audit(pp),**audit_room(pp)} for r,pp in zip(rows,a.receipts)}
    trace={ (r['scenario'],r['version']):pp.parent/'trace.csv.gz' for r,pp in zip(rows,a.receipts)}
    for c in result['cases']:
        for v in (67,68):
            act=changed_actions(trace.get((c,v),trace[c,68]),trace[c,70]);check(act['steps']==result['elapsed_steps_per_episode'],'incomplete action traces')
            result['case_deltas'][c][f'vs{v}']['actions']=act
            ref=trace.get((c,v),trace[c,68]).parent;cand=trace[c,70].parent
            result['case_deltas'][c][f'vs{v}']['service']=compare_service(ref,cand)
    result['candidate_rejoin_counters']={r['scenario']:r['rejoin_counters'] for r in rows if r['version']==70}
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
