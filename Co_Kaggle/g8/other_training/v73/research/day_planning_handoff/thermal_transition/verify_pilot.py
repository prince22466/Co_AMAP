"""No training: verify local fitted checkpoints against original known FIT metrics."""
from pathlib import Path
import argparse
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='3'
import unittest
import numpy as np
import joblib
from pilot import (HERE,ALL_FEATURES,PROTO,VARIANTS,build_design,collect,columns,errors,load,predict,require,sha,store)

class CausalInterfaceTest(unittest.TestCase):
    def runTest(self):
        names=('measured_K','delta_measured_K','innovation_kW','innovation_centered_kW','stable',
               'gain_K_per_kW','thermal_memory','prediction_sigma_K','current_pred_K','idle_pred_K',
               'slab_K','slab_coupling','ua_env','slab_gap_K','response_last_power_kW','observed_intercept_kW',
               'observed_conductance_kW_per_K','observed_net_kW','pending_intercept_kW','pending_conductance_kW_per_K',
               'pending_net_kW','outdoor_K','area_cells','wall_exposure','ahu_area_fraction')
        ix={k:i for i,k in enumerate(names)}
        gnames=('comfort_low_K','comfort_high_K','measured_tank_K','clock_hour','weekday','headcount_gateway','schedule_now','schedule_soon')
        gx={k:i for i,k in enumerate(gnames)}
        S=np.zeros((1,2,43),np.float32);G=np.array([[292.,298.,350.,6.,0.,0.,0.,1.]],np.float32)
        for k,v in {'measured_K':295.,'current_pred_K':295.,'idle_pred_K':295.,'gain_K_per_kW':.4,
                    'outdoor_K':291.,'prediction_sigma_K':.02,'ahu_area_fraction':.5}.items():
            S[:,:,ix[k]]=v
        A=np.array([[[-1.,-1.,0.,-1.,-.8,.4,0.,1.,-1.]]*2],np.float32)
        P=np.ones((1,2,1),float);E=np.zeros((1,2),float);V=np.ones((1,2),bool)
        args=(ix,gx,np.array([0,0]),P,E,V)
        D,F=build_design(S,G,A,*args)
        np.testing.assert_array_equal(F['phys'],F['idle'])
        hot=A.copy();hot[:,:,0]=1.;hot[:,:,1]=1.;hot[:,:,2]=1.;hot[:,:,3]=1.;hot[:,:,6]=1.;hot[:,:,8]=1.
        Dh,Fh=build_design(S,G,hot,*args)
        self.assertTrue(np.all(Fh['phys']>Fh['idle']))
        self.assertTrue(np.all(Dh[:,:,ALL_FEATURES.index('candidate_ahu_run')]==1.))
        cold=hot.copy();cold[:,:,1]=-1.;cold[:,:,3]=-1.
        Dc,Fc=build_design(S,G,cold,*args)
        self.assertTrue(np.all(Fc['phys']<Fc['idle']))
        # Candidate action is explicit; source state and prior command arrays
        # are not mutated, and changing hypothetical count doesn't alter the
        # physical reference. Features contain no room truth or future row.
        np.testing.assert_array_equal(S[:,:,ix['measured_K']],295.)
        np.testing.assert_array_equal(A[:,:,2],0.)
        P2=np.zeros((1,2,2));P2[:,:,1]=1.;E2=np.ones((1,2))
        D2,F2=build_design(S,G,A,ix,gx,np.array([0,0]),P2,E2,V)
        np.testing.assert_array_equal(F2['phys'],F['phys'])
        self.assertTrue(np.all(D2[:,:,ALL_FEATURES.index('v72_expected_count')]==1.))

def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('index',type=Path);q.add_argument('cache',type=Path);a=q.parse_args()
    checks=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CausalInterfaceTest))
    require(checks.wasSuccessful(),'causal feature test failed')
    data=collect(a.index,a.cache);X=data['X'];y=data['y'];base=data['base'];group=data['climate'];case=data['case']
    saved=load(HERE/'oof_metrics.json')
    require(saved['protocol_sha256']==PROTO and saved['source_pins']==data['pins'],'source protocol/pins mismatch')
    variants={"persistence":data['temp'],"idle":data['idle'],"physics_approx":base,
              **{v:np.full(len(y),np.nan) for v in VARIANTS}}
    interval={v:np.full(len(y),np.nan) for v in VARIANTS}
    max_q_error=0.
    for g,fold in saved['folds'].items():
        I=group==g;cal=np.isin(case,fold['interval_cases'])
        for v in VARIANTS:
            z=fold['models'][v];p=HERE/z['checkpoint']
            require(sha(p)==z['model_sha256'],'checkpoint hash changed')
            ck=joblib.load(p) # trusted local-generated artifact; hash checked
            require(ck['protocol_sha256']==PROTO and ck['fit_cases']==fold['train_cases']
                    and tuple(ck['features'])==ALL_FEATURES[:columns(v)],'checkpoint metadata differs')
            m=ck['predictor']
            variants[v][I]=predict(m,v,X[I])+base[I]
            q90=float(np.quantile(np.abs(predict(m,v,X[cal])+base[cal]-y[cal]),.90))
            max_q_error=max(max_q_error,abs(q90-z['q90_K']));interval[v][I]=q90
    scopes={'ALL':np.ones(len(y),bool),**{str(k):case==k for k in sorted(set(case))},
            **{str(k):group==k for k in sorted(set(group))},**{k:v for k,v in data['flags'].items()}}
    for g in sorted(set(group)):
        for k in ('unforced','active_airflow','effective_reheat','cooling_no_reheat','current_or_idle_risk','cold_ambient','hot_ambient'):
            scopes[f'{g}/{k}']=(group==g)&data['flags'][k]
    max_metric_error=0.;nmetric=0
    for s,I in scopes.items():
        for v,p in variants.items():
            z=errors(p[I],y[I]);old=saved['metrics'][s][v]
            require(z['n']==old['n'],'metric support changed')
            for k,val in z.items():
                max_metric_error=max(max_metric_error,abs(float(val)-float(old[k])));nmetric+=1
            if v in interval and I.any():
                widths=interval[v][I]
                cov=float(np.mean(np.abs(p[I]-y[I])<=widths))
                max_metric_error=max(max_metric_error,abs(cov-old['interval_coverage_90_nominal']));nmetric+=1
    print('replay discrepancies',max_q_error,max_metric_error,flush=True)
    require(max_q_error<1.e-12 and max_metric_error<1.e-12,'portable prediction replay differs')
    report=dict(checkpoints_verified=9,rows=len(y),metric_cells=nmetric,max_metric_error=max_metric_error,max_interval_quantile_error=max_q_error,
                fit_performed=False,unit_checks=checks.testsRun,scope='Checkpoint-only verified FIT prediction replay; no training or simulator run')
    store(HERE/'verification.json',report);print(report)
if __name__=='__main__':main()
