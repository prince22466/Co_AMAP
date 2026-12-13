"""Recompute weak-dual bound in exact binary-float arithmetic on saved LP rows."""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, math
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups,grid_side
from ..frontier_budget import lift
from .diagnostic import sha, routes_csv, CASES, BASE, V20, center

def ff(x):return F.from_float(float(x))

def exact_bound(path):
    D=np.load(path);c=[ff(x) for x in D['c']];rhs=F(0);initial=D['x0']
    exact_origin=F(0); exact_primal_gap=F(0);n_nonzero=0
    for px,rv,dv in (('A','b','mu'),('E','e','nu')):
        ptr,idx,val=(D[px+s] for s in ('p','i','v'))
        dual,br=D[dv],D[rv]
        if px=='A':assert np.max(dual,initial=0.)<=0.
        for r,(b,m) in enumerate(zip(br,dual)):
            first,last=ptr[r:r+2]
            ind=idx[first:last];v=val[first:last];bb=ff(b)
            if m:
                mm=ff(m);n_nonzero+=1
                rhs+=mm*bb
                for i,a in zip(ind,v):
                    c[i]-=mm*ff(a)
            residual=sum(ff(a)*ff(initial[i]) for i,a in zip(ind,v) if initial[i])-bb
            exact_origin=max(exact_origin,residual if px=='A' else abs(residual))
    correction=sum(a*ff(l if a>=0 else u) for a,l,u in zip(c,D['l'],D['u']))
    value=rhs+correction
    return dict(bound=float(value),sci_decimal=f'{float(value):.16g}',
                exact_origin_violation_as_float=float(exact_origin),dual_row_nnz=n_nonzero,
                stationarity_l1=float(sum(abs(z) for z in c)),number_of_rows=len(D['b'])+len(D['e']),
                sha=sha(path)),value

def scores(base,report):
    K={n:float(grid_side(n)) for n in range(1,1001)}
    for n,raw in groups(base):K[n]=min(K[n],center(np.asarray(raw,float))[1])
    totals={}
    for radius in (1e-4,1e-3,.008):
        A={}
        for q in report:
            tr=next(y for y in q['trials'] if y['radius']==radius)
            LB=tr['signed_upper_hull']['guard_dual_lower']
            n=q['n']
            cap=q['source_width']+radius*LB
            for k,v in lift(K,n,cap).items():A[k]=max(A.get(k,0.),v)
        totals[str(radius)]=dict(improved_arithmetic_targets=len(A),sum_of_optimistic_improvements=math.fsum(A.values()),
                                 score_if_attained=22.077132078057012-math.fsum(A.values()))
    return totals

def run(base,out):
    assert sha(base)==BASE
    ledger=json.loads((out/'receipt.json').read_text())
    assert tuple(ledger['cases'])==CASES
    assert ledger['v20']==V20
    D=[];rows=[]
    for q in ledger['records']:
        n=q['n'];maxr=q['trials'][-1]
        a,v=exact_bound(out/f'dual{n}.npz')
        orig=maxr['signed_upper_hull'];ref=maxr['signed_upper_cross_solver']
        a['degradation_from_guard']=float(v-ff(orig['guard_dual_lower']))
        assert v>=ff(orig['guard_dual_lower']), (n,a,orig)
        assert a['exact_origin_violation_as_float']<1e-12
        assert abs(orig['primal']-ref['primal'])<1e-7
        assert orig['primal_residual']<1e-8
        files=[q['transport_safe_control']]+[u['verification'] for t in q['trials'] for s in t['branches'] for u in s['finite']
                                          if 'verification' in u and u['verification']['accepted']]
        for info in files:
            path=out/info['file'];assert sha(path)==info['sha'],path
            R=routes_csv(path)
            assert R=={k:tuple(w) for k,w in info['routes'].items()},path
        trial=[dict(radius=y['radius'],
                    guarded_drop_cap=-y['radius']*y['signed_upper_hull']['guard_dual_lower'],
                    unsig_drop_cap=-y['radius']*y['hull']['guard_dual_lower'],
                    best_unverified_float_width=min(f['width'] for h in y['branches'] for f in h['finite']),
                    best_finite_loss_vs_source=min(f['width'] for h in y['branches'] for f in h['finite'])-q['source_width'],
                    approximate_normalized_slope_cap=-y['signed_upper_hull']['guard_dual_lower'],
                    fractional_pairs=y['signed_upper_hull']['fractional_pair_count']) for y in q['trials']]
        a.update(n=n,verified_pinned_replays=len(files),primal=orig['primal'],
                 source_raw_centered_four_routes=q['source_routes']['accepted'],
                 padded_source_delta=q['transport_safe_control']['verified_width']-q['source_width'],
                 analytic_slope=q['slope_analytic'],geometric_trust_box=f'+/- {maxr["radius"]} per xy component and radian')
        D.append(a)
        rows.append(dict(n=n,role=q['role'],source=q['source_width'],verified_best=q['verified_best'],
                         tests=trial,exact_binary_weak_dual=a))
    U=[q for q in ledger['records'] if q['n'] in CASES]
    assert all(q['verified_best'] is None for q in U)
    O=dict(cases=CASES,outer_model_scope='guarded float geometry/signed Taylor, exact on saved binary compiled LP',
           source_hash=BASE,not_a_score_offer=True,rows=rows,
           hypothetical_local_frames_if_caps_attained=scores(base,U),
           no_owned_positive=True,trial_count=sum(len(z['finite']) for r in U for q in r['trials'] for z in q['branches']))
    (out/'compact.json').write_text(json.dumps(O,indent=2)+'\n')
    print([(a['n'],[(b['radius'],b['guarded_drop_cap']) for b in a['tests']]) for a in rows],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("out",type=Path)
    p=a.parse_args();run(p.baseline,p.out)
