import ast,copy,importlib.util,sys,unittest,numpy as np
from pathlib import Path
from fast_rank import fast_rank
R=Path(__file__).parent.resolve()
s=ast.parse((R.parent/'long_research/final_compact_probe/compact_disagreement_0.91_0.5.source.py').read_text())
cls=next(n for n in s.body if isinstance(n,ast.ClassDef) and n.name=='V81Experience')
f=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='rank_delta')
g={'np':np};exec(compile(ast.Module(body=[f],type_ignores=[]),'original_rank','exec'),g);old_rank=g['rank_delta']
class DB:
 EVAL_MIN=16
 def __init__(self,rng,n):
  self.eval_n=rng.integers(0,40,(2,n));self.err_local=rng.random((2,n));self.err_native=rng.random((2,n));self.calls=0
 def interpolate(self,x,mode,ids):
  self.calls+=1;return x[:,:,0].astype(float),x[:,:,1]>.5
class TestRank(unittest.TestCase):
 def test_equal(self):
  rng=np.random.default_rng(42)
  for _ in range(500):
   n=8;db=DB(rng,n);x=rng.random((10,n,3));mode=rng.integers(-1,2,(10,n));ids=np.arange(n);e=rng.random(10)>.5
   a=old_rank(db,x,mode,ids,e);b=fast_rank(db,x,mode,ids,e)
   self.assertEqual(a is None,b is None)
   if a is not None:np.testing.assert_equal(a,b)
 def test_early_gate(self):
  db=DB(np.random.default_rng(12),5);db.eval_n[:]=0
  self.assertIsNone(fast_rank(db,np.zeros((3,5,3)),np.zeros((3,5),int),np.arange(5),np.ones(3,bool)));self.assertEqual(db.calls,0)
class TestCopy(unittest.TestCase):
 def test_transaction(self):
  name='_g8v81_adaptive_flow_occupancy'
  spec=importlib.util.spec_from_file_location(name,R.parent/'long_research/promotion_v82'/f'{name}.py')
  mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
  f=mod.FlowOccupancy(5,state_weight=.15);rng=np.random.default_rng(9);f.N=[3,4];f.P=[rng.random((5,5)),rng.random((5,5))];f.Pstate=[rng.random(5),rng.random(5)];f.state_count=[3,4];f.last_N=4
  baseline=copy.deepcopy(f);exec((R/'fast_copy.py').read_text(),{})
  q=copy.deepcopy(f);q.Pstate[-1]+=2.;q.N.append(7);q.P.append(rng.random((5,5)));q.state_count[-1]+=1;q.last_count+=1
  for k in ('N','state_count'):self.assertEqual(getattr(f,k),getattr(baseline,k))
  for k in ('Pstate','P','last_count'):np.testing.assert_equal(getattr(f,k),getattr(baseline,k))
  self.assertIs(q.P[0],f.P[0]);self.assertIsNot(q.Pstate[1],f.Pstate[1])
if __name__=='__main__':unittest.main()
