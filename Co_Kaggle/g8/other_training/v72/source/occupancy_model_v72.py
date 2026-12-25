"""V72 learned vacancy/occupancy model, NumPy deployment only.

No native vacancy/proposal/count/confidence/cap input. Count allocation is
Dirichlet-multinomial conditional on the actual observed aggregate (unbounded
integer support), future count is a learned hurdle distribution. Direct binary
now/action/joint vacancy and independent building-opening heads are supervised.
"""
import math
import numpy as np
from occupancy_model import CausalFeatures
from spec import ROOM_FEATURES, GLOBAL_FEATURES
V72_FORMAT='v72-variable-support-occupancy-v1'
V72_FEATURE_WIDTH=485
V72_ROOM_HEADS=('vacant_now','vacant_action','vacant_joint','allocation_logit','positive_count_action_lograte')
V72_GROUP_HEADS=('count_concentration','building_occupied_action','opening_within_30m')
V72_CALIBRATION_HEADS=('vacant_now','vacant_action','vacant_joint','building_occupied_action','opening_within_30m')
V72_CRITICAL_ROOM=('measured_K','delta_measured_K','innovation_kW','gain_K_per_kW','thermal_memory','current_pred_K','prediction_sigma_K','outdoor_K')
V72_CRITICAL_GLOBAL=('headcount_gateway','clock_hour','weekday','measured_tank_K')

def v72_sigmoid(x):return 1./(1.+np.exp(-np.clip(np.asarray(x,float),-60.,60.)))
def v72_softplus(x):return np.logaddexp(0.,np.asarray(x,float))
def v72_softmax(x):
    z=np.asarray(x,float);z=z-np.max(z,axis=-1,keepdims=True);a=np.maximum(np.exp(z),1e-12);return a/a.sum(axis=-1,keepdims=True)
def v72_valid_total(x):return math.isfinite(float(x)) and float(x)>=0 and abs(float(x)-round(float(x)))<1e-5

def v72_schedule_pair(x):
    if isinstance(x,dict):x=(x.get('raw_schedule_now'),x.get('raw_schedule_soon'))
    if x is None:return None
    a=np.asarray(x)
    if a.shape!=(2,) or not np.isfinite(a.astype(float)).all() or not np.all((a==0)|(a==1)):return None
    return bool(a[0]),bool(a[1])

class V72FeatureBuilder:
    """Use exactly the predecessor 485-wide transform with heuristic-only
    fields masked and selected causal public history reconstructed locally.
    Raw public schedule is required, never a native holiday interpretation.
    """
    def __init__(self):
        self.rf=list(ROOM_FEATURES);self.gf=list(GLOBAL_FEATURES);self.r={k:i for i,k in enumerate(self.rf)};self.g={k:i for i,k in enumerate(self.gf)}
        self.base=CausalFeatures(self.rf,self.gf);self.reset()
    def reset(self):self.base.reset();self.prev_total=None;self.peak=0.;self.day_steps=0;self.n=None
    def one(self,X,G,X_valid=None,G_valid=None,raw_schedule=None,*,reset=False):
        X=np.asarray(X,float);G=np.asarray(G,float)
        if X.ndim!=2 or X.shape[1]!=len(self.rf) or G.shape!=(len(self.gf),) or len(X)<1:raise ValueError('V72 feature schema mismatch')
        if reset or self.n!=len(X):self.reset();self.n=len(X)
        Xv=np.isfinite(X) if X_valid is None else np.asarray(X_valid,bool)&np.isfinite(X)
        Gv=np.isfinite(G) if G_valid is None else np.asarray(G_valid,bool)&np.isfinite(G)
        if Xv.shape!=X.shape or Gv.shape!=G.shape:raise ValueError('V72 validity-mask shape mismatch')
        total=float(G[self.g['headcount_gateway']]);sched=v72_schedule_pair(raw_schedule)
        support=bool(v72_valid_total(total) and Gv[self.g['headcount_gateway']] and sched is not None and np.all(Xv[:,[self.r[k] for k in V72_CRITICAL_ROOM]]) and np.all(Gv[[self.g[k] for k in V72_CRITICAL_GLOBAL]]))
        # Do not let public normalizer or native heuristic fields leak through
        # old network positions. Native per-room vacancies never passed at all.
        z=G.copy();v=Gv.copy()
        for k in ('inferred_room_cap','hours_until_next_occupancy','headcount_raw','prior_action_count','thermal_steps'):
            z[self.g[k]]=np.nan;v[self.g[k]]=False
        if sched is None:
            for k in ('schedule_now','schedule_soon','day_steps'):
                z[self.g[k]]=np.nan;v[self.g[k]]=False
            self.day_steps=0
        else:
            self.day_steps=self.day_steps+1 if sched[0] else 0
            for k,a in [('schedule_now',float(sched[0])),('schedule_soon',float(sched[1])),('day_steps',float(self.day_steps))]:z[self.g[k]]=a;v[self.g[k]]=True
        if v72_valid_total(total) and Gv[self.g['headcount_gateway']]:
            self.peak=max(self.peak,total);z[self.g['observed_peak_people']]=self.peak;v[self.g['observed_peak_people']]=True
            if self.prev_total is None:z[self.g['headcount_delta']]=np.nan;v[self.g['headcount_delta']]=False
            else:z[self.g['headcount_delta']]=total-self.prev_total;v[self.g['headcount_delta']]=True
            self.prev_total=total
        else:
            for k in ('headcount_gateway','headcount_delta','observed_peak_people'):
                z[self.g[k]]=np.nan;v[self.g[k]]=False
            self.prev_total=None
        z[self.g['num_rooms']]=len(X);v[self.g['num_rooms']]=True
        f,_=self.base.one(X,Xv,z,v,reset=reset)
        if f.shape!=(len(X),V72_FEATURE_WIDTH):raise ValueError('Unexpected V72 feature width')
        return f,support,total

def v72_forward(params,f):
    """f already fit-only normalized, [T,R,D] or [R,D]."""
    h=np.maximum(0.,f@params['W1']+params['b1']);v=np.maximum(0.,h@params['W2']+params['b2']);room=v@params['Wr']+params['br'];group=v.mean(axis=-2)@params['Wg']+params['bg'];return room,group

def v72_dm_current(logit,concentration,total):
    """Marginal vacancy and exact coherent expected count under DM.
    Support is all nonnegative integer counts summing to total, no fixed K.
    No hidden room capacity or actual per-room occupancy is supplied.
    """
    logits=np.asarray(logit,float);R=len(logits);N=int(round(float(total)));pi=v72_softmax(logits)
    if N==0:return np.ones(R),np.zeros(R),pi,float(R*v72_softplus(concentration)+.05)
    tau=float(R*v72_softplus(concentration)+.05);alpha=tau*pi
    if R==1:return np.zeros(1),np.array([float(N)]),pi,tau
    common=math.lgamma(tau)-math.lgamma(tau+N)
    p0=[]
    for a in alpha:
        q=max(tau-float(a),1e-12)
        lp=math.lgamma(q+N)-math.lgamma(q)+common;p0.append(math.exp(min(0.,max(-745.,lp))))
    return np.asarray(p0,float),float(N)*pi,pi,tau

def v72_calibrate(raw,cal):return v72_sigmoid(float(cal['a'])*np.asarray(raw,float)+float(cal['b']))

def v72_admission(score,total,threshold,support=True):
    score=np.asarray(score,float);admit=np.isfinite(score)&(score>=float(threshold)) if support else np.zeros(score.shape,bool)
    # With nonzero actual aggregate at least one room must be occupied, no
    # assumption on people per room. Deterministic minimum confidence reserve.
    if support and float(total)>0 and admit.all():admit[np.argmin(score)]=False
    return admit

class V72Inference:
    def __init__(self,artifact):
        if artifact['format']!=V72_FORMAT or artifact['feature_width']!=V72_FEATURE_WIDTH:raise ValueError('V72 artifact/schema mismatch')
        self.art=artifact;self.params={k:np.asarray(v,np.float32) for k,v in artifact['params'].items()};self.mean=np.asarray(artifact['mean'],np.float32);self.std=np.asarray(artifact['std'],np.float32)
        if self.mean.shape!=(V72_FEATURE_WIDTH,) or self.std.shape!=self.mean.shape or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or np.any(self.std<=0):raise ValueError('V72 invalid normalization')
        if not all(np.isfinite(v).all() for v in self.params.values()):raise ValueError('V72 nonfinite model weights')
        self.cal=artifact['calibration'];self.threshold=float(artifact['admission_threshold']);self.builder=V72FeatureBuilder()
    def reset(self):self.builder.reset()
    def step(self,X,G,X_valid=None,G_valid=None,raw_schedule=None,*,reset=False):
        f,supported,total=self.builder.one(X,G,X_valid,G_valid,raw_schedule,reset=reset);R=len(f);empty=np.zeros(R,float)
        if not supported:
            # Conservative ordinary comfort fallback. Do not copy native
            # vacancy decisions or claim a supported count distribution.
            return {'p_vacant_now':empty.copy(),'p_vacant_now_count_distribution':empty.copy(),'p_vacant_action':empty.copy(),'p_joint_vacant':empty.copy(),'admission_score':empty.copy(),'expected_count_now':empty.copy(),'expected_count_action':empty.copy(),'p_building_occupied_action':None,'p_opening_within_30m':None,'opening_applicable':False,'opening_deployment_enabled':False,'supported':False,'admit_vacant':np.zeros(R,bool)}
        r,g=v72_forward(self.params,np.clip((f-self.mean)/self.std,-8.,8.));pn=v72_calibrate(r[:,0],self.cal['vacant_now']);pa=v72_calibrate(r[:,1],self.cal['vacant_action']);pj=v72_calibrate(r[:,2],self.cal['vacant_joint'])
        dm,expected,pi,tau=v72_dm_current(r[:,3],g[0],total)
        if total==0:pn=np.ones_like(pn) # exact public aggregate fact, not hidden label
        future_expected=(1.-pa)*(1.+v72_softplus(r[:,4]))
        # This conservative min is a decision score, not a calibrated joint
        # probability. The direct joint head is trained on actual both-vacant labels.
        score=np.minimum(np.minimum(pn,pa),np.minimum(pj,dm));admit=v72_admission(score,total,self.threshold)
        return {'p_vacant_now':pn,'p_vacant_now_count_distribution':dm,'p_vacant_action':pa,'p_joint_vacant':pj,'admission_score':score,'expected_count_now':expected,'expected_count_action':future_expected,'p_building_occupied_action':float(v72_calibrate(g[1],self.cal['building_occupied_action'])),'p_opening_within_30m':float(v72_calibrate(g[2],self.cal['opening_within_30m'])),'opening_applicable':bool(total==0),'opening_deployment_enabled':bool(self.art.get('opening_deployment_enabled',False)),'supported':True,'admit_vacant':admit,'dm_concentration':tau}
