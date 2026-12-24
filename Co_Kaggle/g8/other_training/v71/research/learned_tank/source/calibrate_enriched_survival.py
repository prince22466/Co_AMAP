"""One-time fresh ATL calibration of frozen primary native request hazard.
No FIT weight/family/feature changes, no heat or utility calibration, no
independent DEN loader. Group-balanced interval Platt tempered toward identity.
"""
from pathlib import Path
import argparse,json,math
import numpy as np
from scipy.optimize import minimize
from tank_cal_dataset import IDS,dataset_case
from tank_enriched_survival import H,START,sigmoid,cdf,logits,wait_bounds
from train_tank_survival import risk_rows,metrics,macro,weight_group
from tank_dataset import sha,load_json,write_json
RIDGE_TO_IDENTITY=.001
SLOPE_BOUNDS=(0.,5.)
INTERCEPT_BOUNDS=(-20.,20.)
BIN_EDGES=np.array([0.,.01,.025,.05,.1,.25,.5,.75,.9,1.],float)
CAL_SUPPORT=dict(separated_30min_starts_min=10,groups_with_separated_starts_min=2)

def fit_calibrator(es,m):
    Z=[];Y=[]
    for e in es:
        q,y=risk_rows(e);Z.append(logits(e['F'],m)[q]);Y.append(y[q].astype(float))
    z=np.concatenate(Z);y=np.concatenate(Y);w=weight_group(Y);w=w/w.sum()
    if not len(y) or len(set(y.tolist()))<2:
        return dict(slope=1.,intercept=0.,optimizer_success=False,reason='missing positive/negative calibration class',risk_rows=len(y),positive_rows=int(y.sum()))
    def fun(theta):
        s,b=theta;p=s*z+b;dq=sigmoid(p)-y
        loss=float(np.sum(w*(np.logaddexp(0.,p)-y*p))+.5*RIDGE_TO_IDENTITY*((s-1.)**2+b*b))
        grad=np.array([np.sum(w*dq*z)+RIDGE_TO_IDENTITY*(s-1.),np.sum(w*dq)+RIDGE_TO_IDENTITY*b])
        return loss,grad
    opt=minimize(fun,np.array([1.,0.]),jac=True,method='L-BFGS-B',bounds=[SLOPE_BOUNDS,INTERCEPT_BOUNDS],options=dict(maxiter=200,ftol=1.e-12,gtol=1.e-9))
    s,b=map(float,opt.x)
    if not opt.success or not all(math.isfinite(v) for v in (s,b)) or not SLOPE_BOUNDS[0]<=s<=SLOPE_BOUNDS[1]:
        return dict(slope=1.,intercept=0.,optimizer_success=False,reason=str(opt.message),risk_rows=len(y),positive_rows=int(y.sum()))
    return dict(slope=s,intercept=b,optimizer_success=True,iterations=int(opt.nit),loss_identity=float(fun([1.,0.])[0]),loss_calibrated=float(opt.fun),risk_rows=len(y),positive_rows=int(y.sum()),ridge_to_identity=RIDGE_TO_IDENTITY,slope_bounds=SLOPE_BOUNDS,intercept_bounds=INTERCEPT_BOUNDS,scope='one pooled group-balanced interval calibration, order-preserving slope on hazard logits; descriptive CAL only')

def horizon_observed(e,h,scope):
    m=e['idle'] if scope=='all_idle' else e['standby']
    y=e['event']&(e['duration']<=h)
    return m&(y|(e['duration']>=h)),y

def reliability(e,P):
    rows={}
    for j,h in enumerate(H):
        rows[str(h)]={}
        for scope in ('all_idle','public_empty_offschedule'):
            mask,y=horizon_observed(e,h,scope);prob=P[mask,j];y=y[mask]
            b=np.clip(np.searchsorted(BIN_EDGES,prob,side='right')-1,0,len(BIN_EDGES)-2)
            cells=[]
            for k in range(len(BIN_EDGES)-1):
                q=b==k;n=int(q.sum())
                cells.append(dict(lower=float(BIN_EDGES[k]),upper=float(BIN_EDGES[k+1]),n=n,mean_predicted=float(prob[q].mean()) if n else None,observed_rate=float(y[q].mean()) if n else None,positive=int(y[q].sum())))
            rows[str(h)][scope]=dict(observed_anchors=len(prob),positive=int(y.sum()),mean_predicted=float(prob.mean()) if len(prob) else None,observed_rate=float(y.mean()) if len(y) else None,bins=cells)
    return rows

def sensitivity(es,Ps):
    over=[];under=[];rows=[]
    for j,h in enumerate(H):
        group=[]
        for e,P in zip(es,Ps):
            mask,y=horizon_observed(e,h,'public_empty_offschedule')
            if not np.any(mask):continue
            pp=float(P[mask,j].mean());oo=float(y[mask].mean());group.append(dict(id=e['id'],anchors=int(mask.sum()),mean_predicted=pp,observed_rate=oo,error=pp-oo))
        # Descriptive worst mean bias, NOT individual prediction uncertainty
        # or a confidence/conformal guarantee from overlapping anchors.
        over.append(max([0.]+[q['error'] for q in group]) if group else 1.)
        under.append(max([0.]+[-q['error'] for q in group]) if group else 1.)
        rows.append(dict(horizon_ticks=int(h),groups=group))
    return dict(horizons_ticks=[int(x) for x in H],worst_group_mean_overprediction=over,worst_group_mean_underprediction=under,group_means=rows,
                semantics='Empirical group-mean CAL sensitivity only, not calibrated per-room/per-anchor confidence or permission for storage expansion. Lower CDF uses reverse cumulative minimum to preserve monotonic lower envelope; upper CDF forward cumulative maximum.')

def bounds(P,s):
    p=np.asarray(P,float);lo=np.clip(p-np.asarray(s['worst_group_mean_overprediction']),0.,1.);hi=np.clip(p+np.asarray(s['worst_group_mean_underprediction']),0.,1.)
    lo=np.minimum.accumulate(lo[:,::-1],axis=1)[:,::-1];hi=np.maximum.accumulate(hi,axis=1)
    assert np.all(lo<=p+1e-12) and np.all(p<=hi+1e-12)
    return lo,hi

def timing_metrics(e,P):
    m=e['idle']&((e['event']&(e['duration']<=H[-1]))|(e['duration']>=H[-1]))
    actual=np.minimum(e['duration'][m],H[-1])/12.
    if not len(actual):return dict(observed_restricted_anchors=0)
    preds=np.asarray([wait_bounds(x) for x in P[m]])
    return dict(observed_restricted_anchors=len(actual),actual_mean_restricted_hours=float(actual.mean()),predicted_mean_lower_hours=float(preds[:,0].mean()),predicted_mean_upper_hours=float(preds[:,1].mean()),midpoint_MAE_hours=float(np.mean(abs(preds.mean(1)-actual))),scope='Expected waiting truncated at 24h; lower/upper are discretization bounds on expectation, not intervals containing individual realized duration.')

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--collection-lock',type=Path,required=True);p.add_argument('--cal-lock',type=Path,required=True);p.add_argument('--approved-cal-lock-sha',required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--root-approved-calibration',action='store_true',required=True);a=p.parse_args()
 assert sha(a.cal_lock)==a.approved_cal_lock_sha;lock=load_json(a.cal_lock);coll=load_json(a.collection_lock);art=load_json(a.model)
 assert sha(a.collection_lock)==lock['collection_lock_sha256'] and sha(a.model)==lock['frozen_model_sha256'] and sha(a.model)==coll['frozen_primary_model_sha256'] and art['predictor_FIT_gate']['predictor_FIT_gate'] and not art['calibration_accessed'] and not art['independent_accessed'] and not art['qualified_for_control']
 assert tuple(lock['cal_ids'])==IDS;here=Path(__file__).resolve().parent
 for k,h in lock['sources'].items():assert sha(here/k)==h,k
 for ident in IDS:
    d=a.data_root/'episodes'/ident;pin=lock['data_pins'][ident];assert sha(d/'receipt.json')==pin['receipt_sha256'] and sha(d/'data.npz')==pin['data_sha256']
 assert not a.out.exists();a.out.mkdir();es=[dataset_case(a.data_root,coll,i,include_aux=False) for i in IDS]
 # Calibration only selected fixed primary, comparators remain frozen.
 cal=fit_calibrator(es,art['selected_model']);Ps=[];rows={k:[] for k in ('uncalibrated','calibrated','clock_weather','native_like')};rel=[];wait=[]
 for e in es:
    raw=cdf(e['F'],art['selected_model']);p=cdf(e['F'],art['selected_model'],cal)
    assert np.isfinite(p).all() and (p>=0.).all() and (p<=1.).all() and (np.diff(p,axis=1)>=-1.e-12).all()
    Ps.append(p)
    for k,q in [('uncalibrated',raw),('calibrated',p),('clock_weather',cdf(e['F'],art['clock_model'])),('native_like',e['native_cdf'])]:
        rows[k].append(metrics(e,q))
    rel.append(dict(id=e['id'],uncalibrated=reliability(e,raw),calibrated=reliability(e,p)))
    wait.append(dict(id=e['id'],uncalibrated=timing_metrics(e,raw),calibrated=timing_metrics(e,p)))
 s=sensitivity(es,Ps)
 for p in Ps:
    lo,hi=bounds(p,s);assert (np.diff(lo,axis=1)>=-1.e-12).all() and (np.diff(hi,axis=1)>=-1.e-12).all()
 art.update(calibration=cal,calibration_accessed=True,calibration_ids=list(IDS),frozen_fit_model_sha256=sha(a.model),calibration_data_lock_sha256=sha(a.cal_lock),calibration_group_sensitivity=s,delivered_heat_model_qualified=False,retention_utility_model_qualified=False,qualified_for_control=False)
 write_json(a.out/'model.json',art)
 write_json(a.out/'calibration_metrics.json',dict(scope='CAL descriptive, no independent DEN, no heat/utility calibration, no model family or weights changed. Exact monotone cumulative survival and group mean sensitivity envelopes verified.',calibration=cal,rows=rows,macro={k:macro(v) for k,v in rows.items()},reliability=rel,timing=wait,group_sensitivity=s,horizon_probability_monotone=True))
 print('model SHA',sha(a.out/'model.json'),'metrics SHA',sha(a.out/'calibration_metrics.json'),'calibration',cal)
