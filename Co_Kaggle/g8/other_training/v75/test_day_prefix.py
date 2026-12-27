"""Parity of reconstructed V75 prefix using exact source from pinned V75."""
import ast
import json
from pathlib import Path
import time
import unittest
from types import SimpleNamespace
import numpy as np
from day_prefix import patch_source

ROOT=Path(__file__).resolve().parents[1]
def setup():
    import os
    notebook=Path(os.environ.get('V75_PREFIX_BASE',ROOT/'v75.ipynb'))
    n=json.loads(notebook.read_text())
    src=next(''.join(c['source']) for c in n['cells'] if c['cell_type']=='code' and 'V74_VACANCY_ENABLED=True' in ''.join(c['source']))
    patched=patch_source(src)
    t=ast.parse(patched)
    keep={'day_count_mixture','v75_day_count_prefix','_v75_day_count_prefix_impl','_v75_prefix_eligible'}
    # Extract actual functions, boolean/cache and scalar resource limits only.
    nodes=[]
    for node in t.body:
        if isinstance(node,ast.FunctionDef) and node.name in keep:nodes.append(node)
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in (
                'V75_DAY_PREFIX_ENABLED','_v75_checked_day_arrays','V72_TRAJECTORY_SCRATCH_BYTES'):
            nodes.append(node)
        if isinstance(node,ast.Import) and any(x.asname=='_v75_weakref' for x in node.names):
            nodes.append(node)
    ns={'np':np}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<actual prefix source>','exec'),ns)
    return ns

def hist(R=16,K=33,nd=10,seed=5):
    rng=np.random.default_rng(seed)
    completed=[]
    for j in range(nd):
        p=rng.random((288,R,K),dtype=np.float32)
        p/=p.sum(-1,keepdims=True)
        h=rng.integers(0,32,288,dtype=np.int32)
        v=np.ones(288,bool)
        for a in p,h,v:a.setflags(write=False)
        completed.append((p,h,v))
    candidates=tuple((d,o,-.025*abs(o)-.045*(nd-j-1)) for j,d in enumerate(completed) for o in (-12,-6,-3,0,3,6,12))
    S=SimpleNamespace(_group=0,_future_disabled_day=False,_completed=[completed,[]],_candidates=candidates)
    for k in ('_sum24','_sum72','_sum_all'):
        a=rng.random((len(candidates),R+1,2))
        a[...,1]+=1
        setattr(S,k,a)
    S._ratio=lambda v:np.divide(v[...,0],v[...,1],out=np.zeros_like(v[...,0]),where=v[...,1]>1.e-10)
    return S

class PrefixTests(unittest.TestCase):
    def setUp(self):self.ns=setup()
    def test_exact_prefix(self):
        for R,K,nd in [(2,5,3),(8,15,5),(16,33,10)]:
            h=hist(R,K,nd)
            for s in [0,5,12,71,150,260,271,280,285]:
                args=(h,R,s,s+2,288,0.)
                q=self.ns['day_count_mixture'](*args);p=self.ns['v75_day_count_prefix'](*args)
                self.assertIsNotNone(q);self.assertIsNotNone(p)
                self.assertEqual(len(p),min(13,len(q)))
                np.testing.assert_array_equal(q[:len(p)],p)
    def test_fallback_and_full_tail_coverage(self):
        h=hist(R=2,K=5,nd=3)
        f=self.ns['v75_day_count_prefix'];g=self.ns['day_count_mixture']
        args=(h,2,30,32,288,0.)
        # Mutable donor forces full fallback.
        h._completed[0][0][0].setflags(write=True)
        np.testing.assert_array_equal(g(*args),f(*args))
        p=h._completed[0][0][0];p.setflags(write=False)
        # New malformed complete donor is invalid only in omitted tail.
        d=h._completed[0][1];p=d[0].copy();p[-1,0,:]=.0;p.setflags(write=False)
        repl=(p,d[1],d[2]);h._completed[0][1]=repl
        h._candidates=tuple((repl if a is d else a,o,w) for a,o,w in h._candidates)
        self.assertIsNone(g(*args));self.assertIsNone(f(*args))
        # Remove offset<=0: prefix covered, full day missing tail.
        h=hist(R=2,K=5,nd=3)
        keep=np.array([o>0 for _,o,_ in h._candidates])
        h._candidates=tuple(c for c,k in zip(h._candidates,keep) if k)
        for k in ('_sum24','_sum72','_sum_all'):setattr(h,k,getattr(h,k)[keep])
        args=(h,2,30,32,288,0.)
        self.assertIsNone(g(*args));self.assertIsNone(f(*args))
        # Resource gate is determined by the complete legacy horizon.
        h=hist(R=16,K=200,nd=3)
        args=(h,16,30,32,288,0.)
        self.assertIsNone(g(*args));self.assertIsNone(f(*args))
    def test_disable(self):
        h=hist(R=2,K=5,nd=3)
        args=(h,2,30,32,288,0.)
        self.ns['V75_DAY_PREFIX_ENABLED']=False
        np.testing.assert_array_equal(self.ns['day_count_mixture'](*args),
                                      self.ns['v75_day_count_prefix'](*args))

def bench():
    ns=setup()
    for R,K,nd in [(2,5,3),(16,33,10)]:
        h=hist(R,K,nd)
        slots=list(range(24,60))
        def measure(key):
            fn=ns[key];fn(h,R,30,32,288,0.)
            start=time.perf_counter()
            for s in slots:fn(h,R,s,s+2,288,0.)
            return (time.perf_counter()-start)*1000/len(slots)
        a=measure('day_count_mixture');b=measure('v75_day_count_prefix')
        print(json.dumps(dict(R=R,K=K,days=nd,slots=len(slots),legacy_ms=a,prefix_ms=b,speedup=a/b)))
if __name__=='__main__':
    unittest.main(exit=False,verbosity=2)
    bench()
