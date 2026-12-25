"""Bounded runtime wrapper for the final V72 research replacement.

The variable-support count model does not infer a maximum room occupancy.
Only projected numerical workload and actual public validity can abstain.
The resource envelope is an engineering implementation constraint, not a
building/city/occupancy parameter. No learned probability is clipped to fit it.
"""
import numpy as np
from occupancy_model_v72_filter import filter_predict
from occupancy_model_v72_reliability import V72ReliabilityInference, reliability_score
from occupancy_model_v72 import v72_admission, v72_valid_total

FINAL_RESOURCE_LIMITS={'estimated_peak_working_bytes':256*1024*1024,
                       'estimated_signed_conditioning_work':2_000_000_000}

def transition_work(R,N0,N1):
    """Integer-only conservative shape/work bound before any count allocation.

    Include old-count departure normalization, two joint tensors, the signed
    bin mask scan, signed/present dynamic programming (including tilted
    fallback), and linear feature state. Constants bound simultaneous array
    families conservatively, not an observed byte or FLOP measurement.
    """
    R,N0,N1=int(R),int(N0),int(N1)
    Q=N0+N1+1;target=max(0,N1-N0+R*N0)
    pairs=(N0+1)*(N1+1);departure=(N0+1)*N0
    count_state=R*(N0+N1+2)
    bytes_est=8*(32*R*pairs+24*R*departure+8*(R+1)*(target+1)+8*(R+1)*(N1+1)+12*R*Q+96*count_state)
    # The per-signed-bin boolean indexing loop scans the whole count-pair
    # table for each k, even when only a few pair entries have that delta.
    signed_scan=(1+2*R)*Q*pairs
    signed_dp=8*R*Q*(target+1)+128*R*Q
    present_dp=8*R*(N1+1)*(N1+1)+128*R*(N1+1)
    work=signed_scan+signed_dp+present_dp+40*R*pairs+40*R*departure+96*count_state
    return bytes_est,work

def initial_and_future_work(R,N):
    """Guard posterior initialization and current-count future summary.

    future_summary normalizes truncated departures on a dense
    [R,N+1,N] array even after a tiny previous→huge current-count jump.
    """
    R,N=int(R),int(N);Q=N+1
    square=R*Q*N
    return 8*(24*square+96*R*Q+4*Q),40*square+96*R*Q

def resource_envelope(model,R,N,limits=FINAL_RESOURCE_LIMITS):
    """Evaluate every actual and prospective shape before count allocation."""
    R=int(R)
    if R<1 or not v72_valid_total(N):
        return False,{'reason':'invalid_public_total_or_geometry','estimated_peak_working_bytes':None,'estimated_signed_conditioning_work':None}
    N=int(round(N));pairs=[]
    if model.prev_total is not None:pairs.append((int(model.prev_total),N))
    if model.older_total is not None and model.prev_total is not None:pairs.append((int(model.older_total),int(model.prev_total)))
    # Always include the prospective same-total support, not only after
    # reset: a large upward jump can have a small old×new transition but
    # huge current-count future/next-state arrays.
    pairs.append((N,N))
    stats=[transition_work(R,a,b) for a,b in pairs]
    stats.append(initial_and_future_work(R,N))
    # Sum per-phase estimates instead of assuming no overlap between live
    # posterior/history/work arrays. Deliberately conservative envelope.
    peak=sum(x[0] for x in stats);work=sum(x[1] for x in stats)
    ok=peak<=limits['estimated_peak_working_bytes'] and work<=limits['estimated_signed_conditioning_work']
    return ok,{'reason':'supported' if ok else 'numerical_resource_envelope','estimated_peak_working_bytes':peak,'estimated_signed_conditioning_work':work}

def guarded_reliability_step(model,features,event,es,ct,N,ok,limits=FINAL_RESOURCE_LIMITS):
    # A rejected frame must not leave the prior posterior or event history
    # in the physical model: the next supported frame is a fresh sequence.
    if not ok:
        model.reset();features.reset()
        return None,None,{'reason':'invalid_public_observation','estimated_peak_working_bytes':None,'estimated_signed_conditioning_work':None}
    ready,resource=resource_envelope(model,len(event),N,limits)
    if not ready:
        model.reset();features.reset()
        return None,None,resource
    v,x=features.step(model,event,es,ct,N,True)
    if x is None:
        model.reset();features.reset()
        resource={**resource,'reason':'numerical_conditioning_failed'}
    return v,x,resource

class V72FinalReliabilityInference(V72ReliabilityInference):
    """Same actor API as the earlier frozen learned reliability model.
    Admission branch is selected on FIT only and immutable after calibration.
    """
    def __init__(self,artifact):
        super().__init__(artifact)
        if artifact.get('resource_limits')!=FINAL_RESOURCE_LIMITS or artifact.get('selected_admission') not in ('reliability','primary'):
            raise ValueError('final V72 runtime/protocol mismatch')
    def step(self,X,G,X_valid=None,G_valid=None,raw_schedule=None,*,reset=False):
        if reset:self.reset()
        e,s,c,N,ok=self.base.features.step(X,G,X_valid,G_valid,raw_schedule,reset=reset)
        v,F,resource=guarded_reliability_step(self.base,self.rf,e,s,c,N,ok,self.art['resource_limits']);R=len(X)
        if F is None:
            z=np.zeros(R,float)
            return {'supported':False,'admit_vacant':np.zeros(R,bool),'p_vacant_now':z.copy(),'p_vacant_action':z.copy(),'p_joint_vacant':z.copy(),'p_vacant_now_count_distribution':z.copy(),'admission_score':z.copy(),'expected_count_now':z.copy(),'expected_count_action':z.copy(),'p_building_occupied_action':None,'p_opening_within_30m':None,'opening_applicable':False,'opening_deployment_enabled':False,'resource_diagnostic':resource}
        p=filter_predict(self.art['base_filter'],v,c,N)
        score=reliability_score(self.art,F) if self.art['selected_admission']=='reliability' else p['admission_score']
        p['admission_score']=score;p['room_supported']=np.asarray(s,bool).copy()
        p['admit_vacant']=v72_admission(score,N,self.art['admission_threshold'],True)&p['room_supported'];p['resource_diagnostic']=resource;return p
