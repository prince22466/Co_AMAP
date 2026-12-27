"""Nonphysical checks of pinned V76 baseline vs patched production definitions.

Usage: OPENBLAS_NUM_THREADS=1 python test_patch_occ.py
For the optional gateway smoke set CO_AMAP_REPO path and PYTHONPATH to gymnasium.
"""
import json, os, sys, tempfile, types, unittest
from pathlib import Path
import numpy as np
from patch_occ import patch_source
HERE=Path(__file__).resolve().parent
BASE=Path(os.environ['V76_BASE_NOTEBOOK']).resolve()
nb=json.loads(BASE.read_text())
controller=next(c for c in nb['cells'] if c['cell_type']=='code' and 'class V72TrajectoryBackend' in ''.join(c['source']))
src=''.join(controller['source'])
def load(s, name):
    k=types.ModuleType('kaggle_evaluation')
    k.smart_buildings_inference_server=types.SimpleNamespace(Policy=object)
    sys.modules[k.__name__]=k
    m=types.ModuleType(name);sys.modules[name]=m
    exec(compile(s,'<occupancy controller>', 'exec'),m.__dict__)
    return m
old=load(src,'occupancy_v76_orig');new=load(patch_source(src),'occupancy_v76_fix')
class Tests(unittest.TestCase):
 def test_bands(self):
    rng=np.random.default_rng(42)
    for n,width in [(1,1),(127,31),(128,4),(256,1),(257,34),(257,114),(640,61)]:
        R=5
        a=rng.random((R+1,n));b=rng.random((R+1,n))
        a[a<.35]=0;b[b<.4]=0
        a[0]=0;a[0,0]=1;b[R]=0;b[R,0]=1
        for i in range(R):
            expected=np.convolve(a[i],b[i+1])[:n][::-1][:width]
            actual=new._v76_total_band(a,b,i,width)
            np.testing.assert_array_equal(actual==0,expected==0)
            np.testing.assert_allclose(actual,expected,rtol=3e-15,atol=0.)
 def test_signed_and_shadow_conditioning(self):
    rng=np.random.default_rng(538)
    for R,N,P in [(1,14,9),(3,0,20),(6,2,2),(8,231,61),(16,410,84)]:
        for exponent in [1,8,90]:
            a=rng.random((R,P))**exponent;a[a < 1e-110]=0.
            for fn in ['fast_condition','_condition_nonnegative_columns']:
                x=getattr(old,fn)(a,N);y=getattr(new,fn)(a,N)
                self.assertEqual(x is None,y is None)
                if x is None:continue
                np.testing.assert_allclose(x,y,rtol=2e-12,atol=1e-14)
                np.testing.assert_array_equal(x==0,y==0)
            delta=np.clip(rng.normal(size=a.shape),-1.,1.)
            try:x=old.v72_trajectory_condition_factor(a,delta)
            except ArithmeticError:
                with self.assertRaises(ArithmeticError):new.v72_trajectory_condition_factor(a,delta)
            else:
                y=new.v72_trajectory_condition_factor(a,delta)
                np.testing.assert_allclose(x,y,rtol=2e-12,atol=1e-14)
                np.testing.assert_array_equal(x==0,y==0)
                np.testing.assert_array_equal(old.v72_trajectory_joint_map(x),new.v72_trajectory_joint_map(y))
 def test_poisson_constants(self):
    for k in [np.array([3,-1,0,4]),np.array([1023,1024,1025,2049]),np.array([],int)]:
        np.testing.assert_array_equal(old.log_poisson(k,.03),new.log_poisson(k,.03))
 @staticmethod
 def compare(x,y):
    if isinstance(x,dict):
        assert set(x)==set(y),(set(x),set(y))
        for k in x:Tests.compare(x[k],y[k])
    elif isinstance(x,(float,np.floating)) or (isinstance(x,np.ndarray) and x.dtype.kind=='f'):
        np.testing.assert_allclose(x,y,rtol=1e-11,atol=1e-13)
    else:np.testing.assert_array_equal(x,y)
 def test_trajectory_history_overnight_and_growth(self):
    a=old.V72TrajectoryHistory();b=new.V72TrajectoryHistory()
    rng=np.random.default_rng(123);r=4
    for tick in range(288+19):
        hour=tick%288/12
        if tick<5 or tick>280:
            n=0 if tick%3 else 14
        else:n=0
        # Fabricated valid per-room posterior whose means sum to N.
        p=old.initial_dist(r,n);factor=rng.random(p.shape)
        x=a.step(p,factor,n,hour,tick//288,room_key='same');y=b.step(p,factor,n,hour,tick//288,room_key='same')
        self.compare(x,y)
    self.assertTrue(a._completed[a._group])
 def test_sequential_learned_observer(self):
    for R,counts in ((4,[0,0,12,24,24,23,26,12,0]),(16,[0,39,42,45,46,46,44,0])):
        a=old.V75ScalingBackend(old.V72_ARTIFACT);b=new.V75ScalingBackend(new.V72_ARTIFACT)
        for t,n in enumerate(counts):
            X=np.ones((R,len(old.ROOM_FEATURES)),np.float32)
            G=np.ones(len(old.GLOBAL_FEATURES),np.float32);G[[0,4,5,9]]=[n,(t+80)/12,0,R]
            X[:,old.ROOM_FEATURES.index('innovation_kW')]=np.linspace(-.2,.3,R)
            X[:,old.ROOM_FEATURES.index('innovation_centered_kW')]=np.linspace(.1,.2,R)
            X[:,old.ROOM_FEATURES.index('area_cells')]=np.linspace(10,30,R)
            self.compare(a.step(X,G,raw_schedule=(True,True)),b.step(X,G,raw_schedule=(True,True)))
 @unittest.skipUnless(os.environ.get('CO_AMAP_REPO'),'Set CO_AMAP_REPO and PYTHONPATH to test organizer gateway')
 def test_organizer_gateway(self):
    sys.path.insert(0,str(HERE.parents[2]/'v75'))
    import benchmark_combined
    import copy
    doc=copy.deepcopy(nb)
    for c in doc['cells']:
        if c['cell_type']=='code' and 'class V72TrajectoryBackend' in ''.join(c['source']):
            c['source']=patch_source(src).splitlines(keepends=True)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        f=Path(tmp)/'candidate.ipynb';f.write_text(json.dumps(doc))
        for n,people,ticks in [(4,12,range(81,94)),(16,45,range(197,208))]:
            result=benchmark_combined.run(BASE,f,n,people,ticks)
            assert result['paired_exact_actions']==len(ticks),result
            assert result['learned_supported_steps']>0,result
if __name__=='__main__':unittest.main(verbosity=2)
