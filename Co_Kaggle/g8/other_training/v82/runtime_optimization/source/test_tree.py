import os,sys,unittest,time,json
from pathlib import Path
import numpy as np
R=Path(__file__).parent.resolve();sys.path.insert(0,str(R.parent/'repo'))
from Co_Kaggle.g8.rl.common.simulator import load_controller
class TestTree(unittest.TestCase):
 def test_exact_frozen_heads(self):
  cl=load_controller(81,path=R/'flow_rank_tree.ipynb');g=cl.get_action.__globals__
  models={'pulse':g['_v81_pulse_model'],'heat_clf':g['_v81_heat_model']['clf'],'heat_reg':g['_v81_heat_model']['reg'],'prior':g['_v81_prior_model']['model']}
  rng=np.random.default_rng(128);res={}
  for k,m in models.items():
   a=m.arrays;X=rng.normal(size=(300,m.n_features_in_));X[rng.random(X.shape)<.1]=np.nan
   nodes=np.flatnonzero(~a['leaf'].astype(bool));i=rng.choice(nodes,80)
   for j,node in enumerate(i):
    f=int(a['feature'][node]);v=a['threshold'][node];X[3*j,f]=v;X[3*j+1,f]=np.nextafter(v,-np.inf);X[3*j+2,f]=np.nextafter(v,np.inf)
   ref=g['_v82_tree_native'](m,X);out=m._raw(X);np.testing.assert_array_equal(out,ref);self.assertTrue(m._v82_jit_ok)
   z=X[:30].copy();t=time.perf_counter()
   for _ in range(25):g['_v82_tree_native'](m,z)
   old=time.perf_counter()-t;t=time.perf_counter()
   for _ in range(25):m._raw(z)
   new=time.perf_counter()-t
   res[k]={'reference_ms':old*40,'optimized_ms':new*40,'speedup':old/new}
  print(json.dumps(res,indent=2));(R/'tree_benchmark.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':unittest.main()
