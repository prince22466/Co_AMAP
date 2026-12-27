"""Synthetic kernel parity and timing, no simulator or live data."""
import json, os, sys, types, math, time, unittest
from pathlib import Path
import numpy as np
from occ_speed import patch_source

NOTEBOOK=Path(os.environ['V75_NOTEBOOK'])
def load():
    mod=types.ModuleType('v75_occ_test')
    sys.modules[mod.__name__]=mod
    stub=types.ModuleType('kaggle_evaluation')
    stub.smart_buildings_inference_server=types.SimpleNamespace(Policy=object)
    sys.modules['kaggle_evaluation']=stub
    code=next(''.join(c['source']) for c in json.loads(NOTEBOOK.read_bytes())['cells'] if c['cell_type']=='code' and 'class V72TrajectoryBackend' in ''.join(c['source']))
    if 'V75_OCC_SPEED_ENABLED = True' not in code:
        code=patch_source(code)
    exec(compile(code,'<V75 speed>','exec'),mod.__dict__)
    return mod
M=load()
ART=M.V72_ARTIFACT['base_filter']

def fixture(R,N,slot):
    X=np.ones((R,len(M.ROOM_FEATURES)),np.float32)
    G=np.ones(len(M.GLOBAL_FEATURES),np.float32)
    G[0]=N; G[4]=slot/12.; G[5]=0; G[9]=R
    X[:,M.ROOM_FEATURES.index('innovation_kW')]=np.linspace(-.2,.3,R)
    X[:,M.ROOM_FEATURES.index('innovation_centered_kW')]=np.linspace(-.1,.2,R)
    X[:,M.ROOM_FEATURES.index('area_cells')]=np.linspace(10,30,R)
    return X,G

def pair(fn,*args):
    M.V75_OCC_SPEED_ENABLED=False
    a=fn(*args)
    M.V75_OCC_SPEED_ENABLED=True
    b=fn(*args)
    return a,b

class KernelTests(unittest.TestCase):
    def test_condition(self):
        rng=np.random.default_rng(42)
        for R,N in ((1,1),(4,1),(4,6),(8,40),(16,80)):
            for kind in range(4):
                p=rng.random((R,N+1))
                if kind==1:p[p<.5]=0
                if kind==2:p=p**300
                if kind==3:
                    p[:]=0;p[:,N//R]=1.
                    if N%R:p[:N%R,N//R]=0;p[:N%R,N//R+1]=1.
                for fn in (M.fast_condition,M._condition_nonnegative_columns):
                    a,b=pair(fn,p,N)
                    self.assertEqual(a is None,b is None)
                    if a is not None:
                        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12)
                        np.testing.assert_array_equal(a==0,b==0)
    def test_map(self):
        rng=np.random.default_rng(43)
        for R,N in ((1,0),(2,2),(4,6),(16,80),(2,300)):
            for p in (np.ones((R,N+1)),rng.random((R,N+1)),np.zeros((R,N+1))):
                a,b=pair(M.v72_trajectory_joint_map,p)
                np.testing.assert_array_equal(a,b)
    def test_transition(self):
        for R,N0,N1 in ((4,6,12),(8,20,11),(16,80,80),(4,20,70),(8,64,1)):
            for sharp in (False,True):
                p=M.initial_dist(R,N0)
                if sharp:
                    counts=np.full(R,N0//R);counts[:N0%R]+=1
                    p[:]=0;p[np.arange(R),counts]=1
                X,G=fixture(R,N0,30)
                e,s,c,_,_=M.FilterFeatures().step(X,G,raw_schedule=(True,True))
                like=M.observation_likelihood(ART['event_model'],e,s,N0,N1,float(ART['likelihood_strength']))
                for fn in (M.transition_joint,M.v72_trajectory_capture_transition):
                    a,b=pair(fn,p,N0,N1,c,ART['transition_model'],like)
                    self.assertEqual(a[1],b[1])
                    np.testing.assert_allclose(a[0],b[0],rtol=1e-10,atol=1e-12)
                    if len(a)==3 and a[2] is not None:
                        np.testing.assert_allclose(a[2],b[2],rtol=1e-10,atol=1e-12)
    def test_backend(self):
        for R,N in ((4,12),(8,40),(16,80)):
            a=M.V75ScalingBackend(M.V72_ARTIFACT)
            b=M.V75ScalingBackend(M.V72_ARTIFACT)
            for i,n in enumerate([0,N//2,N,N,N-1,N,N,0]):
                X,G=fixture(R,n,i+100)
                M.V75_OCC_SPEED_ENABLED=False
                x=a.step(X,G,raw_schedule=(True,True))
                M.V75_OCC_SPEED_ENABLED=True
                y=b.step(X,G,raw_schedule=(True,True))
                for k in ('supported','admit_vacant','room_supported'):
                    np.testing.assert_array_equal(x[k],y[k])
                for k in ('expected_count_now','admission_score','vacancy_now','vacancy_action'):
                    np.testing.assert_allclose(x[k],y[k],rtol=1e-10,atol=1e-12)
                for k in ('map_count','map_supported'):
                    if k in x.get('count_prediction',{}).get('current',{}):
                        np.testing.assert_array_equal(x['count_prediction']['current'][k],y['count_prediction']['current'][k])
if __name__=='__main__':unittest.main(verbosity=2)
