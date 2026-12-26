"""Existing FIT archive action/temperature timing and native comparable baselines.
No fitted or candidate ranking model; case/row arrays remain private.
"""
from pathlib import Path
import numpy as np
import argparse
from pilot import load,require,sha,store,FIT_IDS,PARENT,HERE

def stat(error,sigma,d):
    e=error[d];s=sigma[d]
    if not len(e):return {'n':0}
    er=np.abs(e)
    return dict(n=len(er),mae_K=float(er.mean()),p90_K=float(np.quantile(er,.90)),
                p99_K=float(np.quantile(er,.99)),signed_bias_K=float(e.mean()),
                within_native_sigma=float(np.mean(er<=s)))

def audit(index):
    reg=load(index)['records'];require(len(reg)==9 and {z['scenario']['id'] for z in reg}==set(FIT_IDS),'exact FIT required')
    results=[];pool_current=[];pool_idle=[]
    for z in reg:
        case=z['scenario']['id'];require(z['scenario']['split']=='train' and z['notebook_sha256']==PARENT,'wrong role/parent')
        npz=index.parent/z['relative_npz'];require(sha(npz)==z['data_sha256'],'capture hash mismatch')
        with np.load(npz,allow_pickle=False) as f:
            names=list(f['feature_names']);X=f['X'];clock=f['decision_time'].astype('datetime64[m]')
            receipt=load(npz.parent/'receipt.json')
            require(len(X)==6048 and np.all(np.diff(clock)==np.timedelta64(5,'m')),'chronology differs')
            require(receipt['notebook_sha256']==PARENT and receipt['data_sha256']==z['data_sha256']
                    and receipt['all_actual_prior_emitted_command_checks']==2*len(X),'collector actual-issued checks absent')
            require(np.array_equal(X[1:-1,:,25:34],X[2:,:,34:43],equal_nan=True),'t action slot inconsistency')
            require(np.isfinite(X[1:,:,25:34]).all(),'incomplete emitted action rows')
            temp=X[:,:,names.index('measured_K')].astype(float)
            current=X[:,:,names.index('current_pred_K')].astype(float)
            idle=X[:,:,names.index('idle_pred_K')].astype(float)
            sigma=X[:,:,names.index('prediction_sigma_K')].astype(float)
            # VAV sensor contains pre-solve room temperature, so t+1 sensor
            # is pending command t-1 response; action t's sensor target t+2.
            ec=current[:-1]-temp[1:]
            dc=np.isfinite(ec)&np.isfinite(sigma[:-1])&(sigma[:-1]>=0.)
            # Only exact room AHU-off & zero local valve action t is valid
            # to compare the native unforced forecast; parent's physical
            # encoded legal normalized no-valve is -1. No claimed field
            # metering. Any residual passive thermal response is part of error.
            cmd=X[1:-1,:,25:34]
            off=(cmd[:,:,2]==0.)&(cmd[:,:,1]==-1.)
            ei=idle[:-2]-temp[2:]
            di=off&np.isfinite(ei)&np.isfinite(sigma[:-2])&(sigma[:-2]>=0.)
            valid_transitions=np.isfinite(temp[:-2])&np.isfinite(temp[2:])&np.isfinite(cmd).all(axis=2)
            result=dict(case=case,decisions=len(X),room_count=X.shape[1],all_source_action_slot_reconciliations=int(receipt['all_actual_prior_emitted_command_checks']),
                        complete_action_t_to_delayed_sensor_t_plus_2=int(valid_transitions.sum()),
                        native_current_forecast_t_plus_1=stat(ec,sigma[:-1],dc),
                        native_unforced_forecast_t_plus_2_when_actually_off=stat(ei,sigma[:-2],di))
            results.append(result)
            pool_current.append((ec[dc],sigma[:-1][dc]))
            pool_idle.append((ei[di],sigma[:-2][di]))
    def pooled(items):
        e=np.concatenate([x[0] for x in items]);s=np.concatenate([x[1] for x in items])
        return stat(e,s,np.ones(len(e),bool))
    report=dict(cases=results,
        decisions=int(sum(x['decisions'] for x in results)),
        complete_action_t_to_delayed_sensor_t_plus_2=int(sum(x['complete_action_t_to_delayed_sensor_t_plus_2'] for x in results)),
        native_current_forecast_t_plus_1=pooled(pool_current),
        native_unforced_forecast_t_plus_2_when_actually_off=pooled(pool_idle),
        scope='Actual FIT observed-policy-only archive. VAV sensor is latched at pre-solve true room state; command t acts on physical state during current solve, measured response reaches public VAV sensor at t+2. Current forecast t+1 uses pending prior command; idle t+2 is comparable only actual local AHU off/valve zero. Sigma is native current-forecast tracking statistic, not calibrated t+2 interval. No fitted model or counterfactual action-value claim.')
    store(HERE/'transition_feasibility.json',report)
    print(report['decisions'],report['complete_action_t_to_delayed_sensor_t_plus_2'],report['native_current_forecast_t_plus_1'],report['native_unforced_forecast_t_plus_2_when_actually_off'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('index',type=Path);audit(p.parse_args().index)
