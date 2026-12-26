"""Reproduce the out-of-fold predictions from portable coefficient JSON.

A model for an omitted FIT climate is an evaluation checkpoint only; no
deployment selection or all-FIT refit is provided.
"""
from pathlib import Path
import argparse
import unittest
import numpy as np
from scipy.special import expit
from pilot import (
    HERE, HISTORY, HORIZONS, MODELS, classify_opening, collect, eta_completion,
    forecast, historical_cache, load, require, report, sha
)

def head(checkpoint,D):
    if checkpoint['kind']=='constant_smoothed':
        return np.full(len(D),checkpoint['p'])
    z=np.asarray(D,dtype=float)
    if z.shape[1]!=len(checkpoint['features']):
        raise ValueError('coefficient feature length differs')
    missing=np.isnan(z)
    z=np.where(missing,np.asarray(checkpoint['imputation_medians']),z)
    z=np.column_stack((z,missing[:,checkpoint['missing_indices']]))
    z=(z-np.asarray(checkpoint['scaled_mean']))/np.asarray(checkpoint['scaled_scale'])
    return expit(z@np.asarray(checkpoint['coefficients'])+checkpoint['intercept'])

def serialized_predict(rows,weights):
    result={};X=np.stack([r['features'] for r in rows]);group=np.asarray([r['climate'] for r in rows])
    for name,cols in MODELS.items():
        P=np.empty((len(rows),3+len(HORIZONS)))
        D=X[:,[HISTORY.index(k) for k in cols]]
        for g in sorted(set(group)):
            I=group==g;c=weights[name][g]
            P[I,0]=head(c['applicability'],D[I]);P[I,1]=head(c['risk_given_applicable'],D[I]);P[I,2]=P[I,0]*P[I,1]
            for j,h in enumerate(HORIZONS):P[I,3+j]=head(c[f'eta_by_{int(h)}min'],D[I])
            P[I,3:]=np.maximum.accumulate(P[I,3:],axis=1)
        result[name]=P
    return result

class TestCausalLabels(unittest.TestCase):
    def setUp(self):
        self.clock=np.datetime64('2023-01-03T05:00')+5*np.arange(100).astype('timedelta64[m]')

    def test_building_opening_and_no_arrival(self):
        occ=np.zeros(100);occ[40:]=1
        self.assertEqual(classify_opening(self.clock,occ,20),('opening',40,51))
        self.assertEqual(classify_opening(self.clock,np.zeros(100),20),('no_arrival',None,None))
        self.assertEqual(classify_opening(self.clock,np.zeros(100),40),('incomplete',None,None))
        bad=self.clock.copy();bad[39:]+=np.timedelta64(5,'m')
        self.assertEqual(classify_opening(bad,occ,20),('incomplete',None,None))

    def test_sustained_not_first_touch(self):
        band=np.ones(100,bool);valid=np.ones(100,bool);occ=np.zeros(100,bool)
        occ[40:52]=True
        self.assertEqual(eta_completion(band,valid,occ,20,40,51),(10.,155.))
        band[43]=False
        # First three at 20/21/22 do not qualify; actual later occupied violation.
        self.assertEqual(eta_completion(band,valid,occ,20,40,51),(130.,155.))
        band[51]=False
        self.assertEqual(eta_completion(band,valid,occ,20,40,51),(None,155.))
        valid[44]=False
        self.assertEqual(eta_completion(band,valid,occ,20,40,51),(None,None))

    def test_optional_history_has_no_future_count_dependency(self):
        clock=np.datetime64('2023-01-02T00:00')+5*np.arange(4*288).astype('timedelta64[m]')
        p=np.zeros((len(clock),1,3));p[:,:,0]=.5;p[:,:,1]=.5
        exp=np.full((len(clock),1),.5)
        s=np.ones((len(clock),1),bool)
        a=2*288+60
        baseline=historical_cache(clock,p,s,exp,a,0)
        self.assertEqual(baseline,(.5,.5,0.,.25,2.))
        p[a:,:,0]=0.;p[a:,:,1]=0.;p[a:,:,2]=1.
        exp[a:,:]=2.
        self.assertEqual(historical_cache(clock,p,s,exp,a,0),baseline)

def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('index',type=Path);q.add_argument('cache',type=Path);a=q.parse_args()
    checks = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestCausalLabels))
    require(checks.wasSuccessful(),'causal label tests failed')
    rows,pins=collect(a.index,a.cache)
    oof=load(HERE/'oof_metrics.json');weights=load(HERE/'oof_model_checkpoints.json')
    learned,again=forecast(rows);replayed=serialized_predict(rows,weights)
    err={k:float(np.max(np.abs(learned[k]-replayed[k]))) for k in learned}
    require(max(err.values())<1.e-12,'portable coefficients differ from refitted sklearn')
    require(again==weights,'deterministic coefficients differ')
    fresh=report(rows,replayed,pins)
    max_brier=0.
    for k,g in fresh['groups'].items():
        for m,x in g['models'].items():
            old=oof['groups'][k]['models'][m]
            for label in ('applicability','conditional_risk','joint_risk'):
                if x[label]['n']:
                    max_brier=max(max_brier,abs(x[label]['brier']-old[label]['brier']))
                require(x[label]['n']==old[label]['n'],'metric denominators differ')
            max_brier=max(max_brier,abs(x['eta_horizon_brier']-old['eta_horizon_brier']))
            require(x['observed_eta']==old['observed_eta'],'median timing metrics differ')
    require(max_brier<1.e-12,'replayed Brier differs')
    print({'max_coefficient_prediction_error':err,'max_Brier_error':max_brier,
           'weights_sha256':sha(HERE/'oof_model_checkpoints.json'),'metrics_sha256':sha(HERE/'oof_metrics.json'),
           'scope':'Portable coefficient reproduction of OOF FIT predictions only'})

if __name__=='__main__':main()
