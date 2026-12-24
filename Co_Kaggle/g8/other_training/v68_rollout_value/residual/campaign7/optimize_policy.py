"""Common-seed symmetric two-dimensional policy search; no scalar Q labels or per-city rules."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from score_policy import DIRS,EPS,RADII,digest,save
from census_calibration import verify_census,calibrate
HERE=Path(__file__).resolve().parent
def manifest_cases(stage):
    with (HERE/'manifest.tsv').open() as f:return [x['case'] for x in csv.DictReader(f,delimiter='\t') if x['phase']==stage]
def phase_metadata(stage):
    with (HERE/'manifest.tsv').open() as f:return {x['case']:x for x in csv.DictReader(f,delimiter='\t') if x['phase']==stage}
class UnsupportedEvidence(ValueError):
    pass

SAFETY_FIELDS=('cold_room_steps','hot_room_steps','worst_cold_K','worst_hot_K')
SAFETY_WINDOWS=('full','opening_first_hour')
METRICS=('E','C','D',*[w+'.'+f for w in SAFETY_WINDOWS for f in SAFETY_FIELDS])

def load(p):return json.loads(Path(p).read_text())
def datarows(p):
    with Path(p).open() as f:return [json.loads(t) for t in f if t.strip()]

def policy_set(stage,axes_path,m_radius,cases,mapping):
    if m_radius is None:return dict(phase=stage,axes_sha256=digest(axes_path),menu_radius=None,cases={},stop=True)
    return dict(phase=stage,axes_sha256=digest(axes_path),manifest_sha256=digest(HERE/'manifest.tsv'),optimizer_sha256=digest(Path(__file__)),amendment_sha256=digest(HERE/'POLICY_AMENDMENT.md'),menu_radius=float(m_radius),cases={c:[
        dict(proposal_id=name,theta=np.array(b,float).tolist(),menu_radius=float(m_radius)) for name,b in mapping(c,i)
    ] for i,c in enumerate(cases)},stop=False)

def gradient_design(axes_path,folder,cases):
    """Fixed case order comes from manifest; selected from unlabeled native census only."""
    if list(cases)!=manifest_cases('gradient'):raise ValueError('exact manifest four gradient windows in order')
    rows,counts,provenance=verify_census(folder,axes_path)
    d=calibrate(rows,counts);r=d['menu_radius']
    d.update(census_provenance=provenance,census_amendment_sha256=digest(HERE/'CENSUS_AMENDMENT.md'),
             census_implementation_sha256=digest(HERE/'census_calibration.py'))
    policy=policy_set('gradient',axes_path,r,cases,lambda c,i:[('zero',np.zeros(2)),
        *[(f'd{j}_{label}',sign*DIRS[j]) for j in range(2) for label,sign in [('minus',-1),('plus',1)]]])
    policy.update(census_provenance=provenance,census_amendment_sha256=d['census_amendment_sha256'],
                  census_implementation_sha256=d['census_implementation_sha256'])
    return policy,d

def arr(x):return np.array(x,float)
def outcome(row):
    e=row['outcome_end'];base=arr(e['incumbent']);res=arr(e['challenger']);dv=arr(e['delta'])
    if e.get('relative_to_incumbent_total') is None or e['relative_to_incumbent_total']<=EPS:raise UnsupportedEvidence('whole-window positive matched denominator unavailable')
    den=float(e['relative_to_incumbent_total'])
    if (len(base)!=7 or len(res)!=7 or len(dv)!=7 or not np.isfinite(np.r_[base,res,dv,den]).all() or
        den<=EPS or not np.allclose(dv,res-base,atol=EPS,rtol=1e-10) or
        not np.isclose(den,sum(base[:3]),atol=EPS,rtol=1e-10)):
        raise ValueError('invalid official full-follow-through loss/normalizer')
    tails=[]
    for w in SAFETY_WINDOWS:
        a=row['safety']['incumbent'][w];b=row['safety']['challenger'][w]
        if a is None or b is None or row.get('opening_tick') is None:raise UnsupportedEvidence('no verified next opening')
        if a['n']!=b['n'] or a['occupied_room_steps']!=b['occupied_room_steps']:raise ValueError('nonmatched exogenous room/time safety')
        for f in SAFETY_FIELDS:tails.append(float(b[f]-a[f]))
    target=np.r_[dv[:3]/den,tails]
    if not np.isfinite(target).all():raise ValueError('invalid room outcome')
    return target,dv

def validate_receipt(rec,policy,policy_sha,case):
    if (rec['case']!=case or rec['axes_sha256']!=policy['axes_sha256'] or
        rec['phase']!=policy['phase'] or rec['policy_set_sha256']!=policy_sha or rec['window_steps']!=24):
        raise ValueError('wrong paired policy, case, or interval receipt')
    meta=phase_metadata(policy['phase'])[case]
    if rec['scenario']!=meta['scenario'] or policy.get('manifest_sha256')!=digest(HERE/'manifest.tsv'):
        raise ValueError('native receipt scenario/manifest disagrees with frozen case')
    if rec['zero_nochange_ticks']!=rec['full_end_tick']-rec['window_start_tick'] or rec['zero_nochange_ticks']<24:
        raise ValueError('zero parity must cover entire intervention and follow-through')
    axes={p['proposal_id']:p for p in policy['cases'][case]}
    actual={r['proposal_id']:r for r in rec['rows']}
    if set(axes)!=set(actual) or len(actual)!=len(rec['rows']):raise ValueError('missing or duplicate arms')
    native=None
    for name,r in actual.items():
        p=axes[name]
        if not np.allclose(r['theta'],p['theta'],rtol=0,atol=1e-15) or r['menu_radius']!=p['menu_radius']:
            raise ValueError('wrong arm coefficients')
        v,dv=outcome(r);base=r['outcome_end']['incumbent']
        if native is None:native=base
        if not np.array_equal(native,base):raise ValueError('not common native across arms')
        if not any(p['theta']) and (r['emitted_diff_window'] or r['emitted_diff_after_window'] or
                                    r['hook_switches'] or np.any(v) or np.any(dv)):
            raise ValueError('zero arm failed exact parity')
    return actual

def feasible_descent(g):
    """Constrained linear descent on 2-D directions with a strict-resource interior check."""
    gs=np.array(g,float)
    if gs.shape!=(len(METRICS),2) or not np.isfinite(gs).all():raise ValueError('invalid gradient matrix')
    obj=gs[:3].sum(0);norms=np.linalg.norm(gs,axis=1)
    if np.linalg.norm(obj)<=EPS:return None,'no identifiable aggregate descent'
    ds=[-obj/np.linalg.norm(obj)]
    for v,n in zip(gs,norms):
        if n>EPS:
            t=arr([-v[1],v[0]])/n;ds.extend([t,-t])
    # Energy/carbon must *both* improve. If the ideal total direction is on
    # either resource boundary, include the interior bisector of each
    # adjacent pair of half-space rays; this can select a strict descent.
    angles=sorted({float(np.arctan2(v[1],v[0])%(2*np.pi)) for v in ds})
    for a,b in zip(angles,angles[1:]+[angles[0]+2*np.pi]):
        t=(a+b)/2;ds.append(arr([np.cos(t),np.sin(t)]))
    opts=[]
    for x in ds:
        proj=gs@x
        if (np.max(proj)<=EPS and proj[0]<-EPS and proj[1]<-EPS and sum(proj[:3])<-EPS):
            opts.append((float(obj@x),tuple(x)))
    if not opts:return None,'no joint first-order direction for measured E/C/D and all eight room tails'
    return arr(min(opts,key=lambda x:(x[0],x[1]))[1]),'feasible symmetric central-difference descent'

def fit_gradient(policy,policy_sha,receipts):
    if policy['phase']!='gradient' or policy['stop']:raise ValueError('gradient training not authorized')
    cs=list(policy['cases']);actual={r['case']:r for r in receipts}
    if set(actual)!=set(cs) or len(receipts)!=4:raise ValueError('complete four-window dev gradient only')
    rows=[];projs=[[],[]];active=[False,False];headroom=set()
    for c in cs:
        rec=actual[c]
        try:rr=validate_receipt(rec,policy,policy_sha,c)
        except UnsupportedEvidence as e:return dict(beta=None,reason=f'unsupported prespecified {c}: {e}',windows=rows)
        expect={'zero',*[f'd{j}_{s}' for j in range(2) for s in ('plus','minus')]}
        if set(rr)!=expect:raise ValueError('each case must contain both signs on both directions')
        witnessed=[name for name,r in rr.items() if name!='zero' and qualifies(r)]
        layout=rec['scenario'].split('/')[0]
        if witnessed:headroom.add(layout)
        case=dict(case=c,layout=layout,material_joint_room_safe_arms=witnessed,directions=[])
        for g in range(2):
            pos=rr[f'd{g}_plus'];neg=rr[f'd{g}_minus'];dp=arr(pos['theta']);dm=arr(neg['theta'])
            if not np.allclose(dp,DIRS[g]) or not np.allclose(dm,-dp):raise ValueError('direction assignment mismatch')
            vp,_=outcome(pos);vm,_=outcome(neg)
            hashes=[r.get('window_actions_sha256') for r in (pos,neg)]
            if any(not isinstance(h,str) or len(h)!=64 for h in hashes):raise ValueError('missing actual command trace fingerprint')
            if hashes[0]!=hashes[1] and (pos['emitted_diff_window'] or neg['emitted_diff_window']):active[g]=True
            slope=(vp-vm)/2;projs[g].append(slope)
            case['directions'].append(dict(dir=dp.tolist(),directional_slopes=slope.tolist(),
                         plus_changes=pos['emitted_diff_window'],minus_changes=neg['emitted_diff_window'],
                         plus_metrics=vp.tolist(),minus_metrics=vm.tolist()))
        rows.append(case)
    if not all(active):return dict(beta=None,reason='symmetric perturbation did not identify changes in both directions',
                                    windows=rows,headroom_layouts=sorted(headroom))
    slopes=np.array([np.mean(p,axis=0) for p in projs]);grad=slopes.T@DIRS
    beta,why=feasible_descent(grad)
    if len(headroom)<2:
        why='fewer than two development layouts have any actually strict material joint arm; stop before independent line search'
        beta=None
    return dict(beta=beta.tolist() if beta is not None else None,reason=why,metrics=METRICS,gradient=grad.tolist(),
                projected_change=(grad@beta).tolist() if beta is not None else None,windows=rows,headroom_layouts=sorted(headroom))


def line_design(axes_path,dev_policy,result,caseids):
    if list(caseids)!=manifest_cases('line'):raise ValueError('exact manifest two independent selection windows')
    if result['beta'] is None:return policy_set('line',axes_path,None,caseids,None)
    b=arr(result['beta'])
    return policy_set('line',axes_path,dev_policy['menu_radius'],caseids,lambda c,i:[('zero',[0.,0.]),('half',.5*b),('one',b)])

def qualifies(row):
    v,_=outcome(row)
    return bool(row['emitted_diff_window']>0 and v[0]<-EPS and v[1]<-EPS and v[2]<=EPS
                and sum(v[:3])<=-.001 and np.max(v[3:])<=EPS)

def line_select(policy,policy_sha,receipts):
    if policy['phase']!='line' or policy['stop']:raise ValueError('line-search not authorized')
    cs=list(policy['cases']);actual={r['case']:r for r in receipts}
    if (set(actual)!=set(cs) or len(receipts)!=2 or len({r['scenario'].split('/')[0] for r in receipts})!=2):
        raise ValueError('two distinct validation layouts required')
    try:arm={c:validate_receipt(actual[c],policy,policy_sha,c) for c in cs}
    except UnsupportedEvidence as e:return dict(beta=None,reason='unsupported required development case: '+str(e))
    res=[]
    for k in ('half','one'):
        vals=[]
        for c in cs:
            row=arm[c][k];v,dv=outcome(row);vals.append(dict(case=c,qualified=qualifies(row),change=v.tolist(),
                       absolute_components=dv[:3].tolist(),raw_kwh_delta=float(sum(dv[3:5])),
                       actual_changed_commands=row['emitted_diff_window']))
        res.append(dict(arm=k,eligible=all(r['qualified'] for r in vals),values=vals,
                        relative_mean=float(np.mean([sum(r['change'][:3]) for r in vals]))))
    options=[r for r in res if r['eligible']]
    if not options:return dict(beta=None,reason='no one scale strictly qualified on both validation layouts; no blind',arms=res)
    best=min(options,key=lambda r:(r['relative_mean'],r['arm']!='half'));theta=arm[cs[0]][best['arm']]['theta']
    return dict(beta=theta,menu_radius=policy['menu_radius'],arm=best['arm'],reason='passes two validation layouts; freeze before blind',arms=res)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='operation',required=True)
    a=sub.add_parser('census');a.add_argument('--axes',type=Path,required=True);a.add_argument('--census-root',type=Path,required=True)
    a.add_argument('--cases',nargs=4,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--report',type=Path,required=True)
    a=sub.add_parser('gradient');a.add_argument('--policy',type=Path,required=True);a.add_argument('--receipts',nargs=4,type=Path,required=True)
    a.add_argument('--axes',type=Path,required=True);a.add_argument('--line-cases',nargs=2,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--report',type=Path,required=True)
    a=sub.add_parser('line');a.add_argument('--policy',type=Path,required=True);a.add_argument('--receipts',nargs=2,type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.operation=='census':
        policy,report=gradient_design(args.axes,args.census_root,args.cases)
        report.update(census_sha256=digest(args.census_root/'all_menus.jsonl'),axes_sha256=digest(args.axes));save(args.report,report);save(args.out,policy)
    elif args.operation=='gradient':
        pol=load(args.policy)
        if pol['axes_sha256']!=digest(args.axes):raise ValueError('frozen axes hash mismatch')
        r=fit_gradient(pol,digest(args.policy),[load(p) for p in args.receipts])
        r.update(policy_sha256=digest(args.policy),receipt_sha256=[digest(p) for p in args.receipts])
        save(args.report,r);save(args.out,line_design(args.axes,pol,r,args.line_cases))
    else:
        p0=load(args.policy);r=line_select(p0,digest(args.policy),[load(p) for p in args.receipts])
        r.update(policy_sha256=digest(args.policy),axes_sha256=p0['axes_sha256'],receipt_sha256=[digest(p) for p in args.receipts])
        save(args.out,r)
if __name__=='__main__':main()
