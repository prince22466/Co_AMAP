"""Offline diagnostic: quantize only temporary per-room joints, sum in FP64.

No simulator or weight refit, no runtime changes. Synthetic fixture features
exercise the frozen V72 kernels, not a held-out occupancy validation set.
"""
from pathlib import Path
import json
import numpy as np
from test_scaling import M, fixture, ART

S=Path(__file__).with_name('scaling.py').read_text()
kernel=S[S.index('def v75_stream_transition('):S.index('\ndef v75_stream_future(')]
kernel=kernel.replace('def v75_stream_transition(', 'def precision_transition(').replace('        return joint','        return quantize(joint)')
kernel=kernel.replace('    conditioned = fast_condition(ev, N1-N0+R*N0) if N0 else None','    conditioned = fast_condition(ev, N1-N0+R*N0) if N0 else None\n    stats["signed_condition_none"] += int(bool(N0) and conditioned is None)')
kernel=kernel.replace('    present = fast_condition(present_factor,N1)','    present = fast_condition(present_factor,N1)\n    stats["present_condition_none"] += int(present is None)')
original=M.v75_stream_transition

def run_kernel(storage,prior,N0,N1,context,model,likelihood):
    stats=dict(positive_entries=0,underflow_entries=0,overflow_entries=0,signed_condition_none=0,present_condition_none=0)
    def quantize(joint):
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):
            cast=joint.astype(storage)
        stats['positive_entries']+=int((joint>0).sum())
        stats['underflow_entries']+=int(((joint>0)&(cast==0)).sum())
        stats['overflow_entries']+=int((np.isfinite(joint)&~np.isfinite(cast)).sum())
        return cast.astype(np.float64)
    scope=dict(M.__dict__,quantize=quantize,stats=stats)
    exec(compile(kernel,'<precision diagnostic>','exec'),scope)
    try:
        p,ok=scope['precision_transition'](prior,N0,N1,context,model,likelihood)
        return p,ok,stats
    except (ValueError,ArithmeticError,OverflowError) as e:
        stats['exception']=type(e).__name__
        return None,False,stats

def summary(p,ctx,N):
    a,b,c=M.future_summary(p,ctx,ART['future_model'])
    return M.filter_predict(ART,dict(p0_raw=p[:,0],p_action_raw=a,p_joint_raw=c,
                                   count_now=p@np.arange(p.shape[1]),count_action=b),ctx,N)

def trial(name,R,N0,N1,sharp=False,dense=False):
    prior=M.initial_dist(R,N0)
    if sharp:
        # Exact deterministic aggregate; all other count states impossible.
        counts=np.full(R,N0//R);counts[:N0%R]+=1
        prior=np.zeros_like(prior);prior[np.arange(R),counts]=1.
    X,G=fixture(R,N0,30)
    e,s,c,_,_=M.FilterFeatures().step(X,G,raw_schedule=(True,True))
    like=M.observation_likelihood(ART['event_model'],e,s,N0,N1,float(ART['likelihood_strength']))
    p,ok=original(prior,N0,N1,c,ART['transition_model'],like)
    record=dict(name=name,R=R,N0=N0,N1=N1,exact_supported=bool(ok),
                exact_aggregate_error=float(abs((p@np.arange(N1+1)).sum()-N1)))
    if dense:
        a,valid=M.transition_joint(prior,N0,N1,c,ART['transition_model'],like)
        record['dense_exact_max_abs']=float(abs(a-p).max())
        record['dense_exact_supported']=bool(valid)
    ref=summary(p,c,N1)
    for dtype in (np.float32,np.float16):
        q,yes,stat=run_kernel(dtype,prior,N0,N1,c,ART['transition_model'],like)
        stat['supported']=bool(yes)
        if q is not None:
            v=summary(q,c,N1)
            stat.update(max_p_abs_error=float(abs(p-q).max()),
                        max_expected_count_error=float(abs((p-q)@np.arange(N1+1)).max()),
                        max_raw_vacancy_abs_error=float(abs(p[:,0]-q[:,0]).max()),
                        max_calibrated_diagnostic_score_error=float(abs(ref['admission_score']-v['admission_score']).max()),
                        diagnostic_threshold_flip=int(np.count_nonzero(ref['admit_vacant']!=v['admit_vacant'])),
                        positive_marginal_lost=int(((p>0)&(q==0)).sum()),
                        aggregate_error=float(abs((q@np.arange(N1+1)).sum()-N1)))
        record[np.dtype(dtype).name]=stat
    return record

class AdmissionProbe(M.V75ScaledDiagnostic):
    def step_prepared(self,event,event_support,context,N,ok=True):
        p=super().step_prepared(event,event_support,context,N,ok)
        if p is None:return None
        return dict(p0_raw=p['raw_p0'],p_action_raw=p['raw_p_action'],p_joint_raw=p['raw_p_joint'],count_now=p['expected_count_now'],
                    count_action=p['expected_count_action'],posterior=p['posterior'],conditioning_supported=True)

def sequence(storage=None):
    observer=AdmissionProbe(ART);rf=M.ReliabilityFeatures()
    result=[]
    saved=M.v75_stream_transition
    if storage is not None:
        def variant(p,n0,n1,c,model,like=None):
            q,ok,stat=run_kernel(storage,p,n0,n1,c,model,like)
            if q is None:return M.initial_dist(len(p),n1),False
            return q,ok
        M.v75_stream_transition=variant
    try:
        # This is deliberately not a scored episode; input rows are fabricated
        # sensor features and a deterministic headcount sequence.
        for slot,N in enumerate([0,1,1,1,2,2,1,2,8,2,1,1,3,3,2,0]):
            X,G=fixture(4,N,slot)
            X[:,M.ROOM_FEATURES.index('innovation_kW')]=np.linspace(-.2,.3,4)*(1+slot%3)
            e,s,c,total,ok=observer.features.step(X,G,raw_schedule=(True,True))
            v,F=rf.step(observer,e,s,c,total,ok)
            if F is None:
                observer.reset();rf.reset();result.append(None);continue
            score=M.reliability_score(M.V72_ARTIFACT,F)
            result.append((score,M.v72_admission(score,total,M.V72_ARTIFACT['admission_threshold'],True)&s))
    finally:M.v75_stream_transition=saved
    return result

def admission_probe():
    ref=sequence()
    out={'threshold':M.V72_ARTIFACT['admission_threshold'],'exact_supported':sum(x is not None for x in ref),'exact_admitted_room_ticks':sum(int(x[1].sum()) for x in ref if x is not None)}
    for dtype in (np.float32,np.float16):
        probe=sequence(dtype)
        paired=[(a,b) for a,b in zip(ref,probe) if a is not None and b is not None]
        out[np.dtype(dtype).name]={
          'supported':sum(x is not None for x in probe),
          'admitted_room_ticks':sum(int(x[1].sum()) for x in probe if x is not None),
          'max_reliability_score_abs_difference':max(float(abs(a[0]-b[0]).max()) for a,b in paired),
          'threshold_flips_supported_pairs':sum(int((a[1]!=b[1]).sum()) for a,b in paired),
          'support_mismatch_ticks':sum((a is None)!=(b is None) for a,b in zip(ref,probe))}
    return out

if __name__ == '__main__':
    cases=[
      trial('moderate-increase',4,6,12,dense=True),
      trial('moderate-decrease',8,20,11,dense=True),
      trial('large-steady',16,101,101),
      trial('large-changing',16,101,104),
      trial('rare-concentrated',16,101,104,sharp=True),
      trial('rare-building-arrival',4,20,70,sharp=True,dense=True),
      trial('rare-building-departure',8,64,1,sharp=True,dense=True),
    ]
    print(json.dumps({'cases':cases,'sequential_reliability_probe':admission_probe()},indent=2,allow_nan=False))
