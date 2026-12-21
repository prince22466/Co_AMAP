import numpy as np
from necessary_replacement import signed_frontier
d=signed_frontier(np.diag([-10.,-3.,-1.,2.,6.,11.]),[1,2],2.3)
assert d['min_rank_per_sign']==2
assert np.isclose(d['budgets']['1']['1'],np.sqrt(50))
assert np.isclose(d['budgets']['2']['1'],np.sqrt(5))
print('PASS: independent positive and negative signed diagonal truncations')
