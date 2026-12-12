"""Replays interval certificates, saved displacement outputs, and transport checks.
No LP is constructed or solved by this module.
"""
from pathlib import Path
import sys
import json
from fractions import Fraction as Q
import numpy as np
from material import ensure, certify, gaps, BOUND, folded
from inputs import REGISTRATION,HASH,inputs,decimal,TARGET,S13
from proof import certificate, synthetic, true_pairs


def cross_stats(start,final,keep):
    i,j=np.triu_indices(444,1)
    g=gaps(start,start,i,j)
    v=gaps(final,final,i,j)
    main=keep[i]^keep[j]
    yaw=folded(start[:,2])>np.radians(1)
    joint=main&(yaw[i]|yaw[j])
    def counts(mask):
        old=(g<=1e-7)&mask
        new=(v<=1e-7)&mask
        return dict(total=int(mask.sum()),gap=float(v[mask].min()),old=int(old.sum()),
                    new=int(new.sum()),lost=int((old&~new).sum()),gained=int((new&~old).sum()))
    return dict(all=counts(np.ones(len(i),bool)),cross_parent=counts(main),steep_cross=counts(joint))


def audit_one(start,keep,raw):
    ans={}
    if 'dual' in raw['relaxed']:
        try:
            cert=certificate(decimal(start),raw['relaxed']['dual'])
            ans['lower']=cert
            ans['admission_excluded']=Q(cert['bound'][0])>Q('21.56450')
            ans['below_S13_scalar_excluded']=Q(cert['bound'][0])>=Q(str(S13))
        except (ArithmeticError,ValueError) as exc:
            ans['unresolved']=str(exc)
    if 'centers' in raw['guarded']:
        centers=raw['guarded']['centers']
        end=np.column_stack([np.array(centers,float),start[:,2]])
        rows=decimal(end)
        old=decimal(start)
        ensure([r[:2] for r in rows]==centers,'decimal round trip')
        limit=max(abs(Q(r[t])-Q(o[t])) for r,o in zip(rows,old) for t in (0,1))
        ensure(limit<=Q(1,200),'trust radius')
        ans['max_displacement']=str(limit)
        ans['contacts']=cross_stats(start,end,keep)
        try:
            ans['exact_SAT']=true_pairs(rows,end)
            ans['replay']=certify(end,BOUND)
            worst=max(Q(ans['replay'][path]['width']) for path in ('literal','round_trip','default'))
            ans['eligible']=worst<=Q('21.56450')
            ans['beats_S13_scalar']=worst<Q(str(S13))
        except (ArithmeticError,ValueError) as exc:
            ans['failure']=str(exc)
    return ans


def compare(out):
    def worst(arm):
        if 'replay' not in out[arm]:
            return None
        return max(Q(out[arm]['replay'][mode]['width']) for mode in ('literal','round_trip','default'))
    c,s=worst('crossed'),worst('straight')
    if c is not None and s is not None:
        return dict(straight_minus_crossed=str(s-c),crossed_method_win=bool(
            out['crossed']['eligible'] and s-c>Q(1,10**7)))
    return dict(crossed_method_win=False,reason='missing validated endpoint')


def verify(s13,file):
    r=json.loads(Path(file).read_text())
    ensure(r['registration']==REGISTRATION and r['stage1']==HASH,'receipt')
    ensure(synthetic()==r['analytic'],'synthetic')
    results={}
    for key,(z,keep,sha) in inputs(s13).items():
        raw=r['arms'][key]
        ensure(sha==raw['sha'],'initial')
        results[key]=audit_one(z,keep,raw)
        ensure(results[key]==raw['audit'],'audit '+key)
    ensure(r['comparison']==compare(results),'comparison')
    print('Independent replay complete',r['comparison'])


if __name__=='__main__':
    verify(sys.argv[1],sys.argv[2])
