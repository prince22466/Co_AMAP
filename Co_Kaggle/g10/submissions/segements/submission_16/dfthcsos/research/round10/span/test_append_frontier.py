"""Small diagonal oracle: singular-tail relaxation is attained for this fixture."""
import numpy as np
from append_frontier import frontier
t=np.diag([6.,5.,4.,3.,2.,1.])
d=frontier(t,np.eye(6)[:,:1],5,2.1)
assert d["no_append_fewer_than"]==4
assert np.isclose(d["start_floor_ha"],np.sqrt(55.))
for row in d["frontier"]:
    k=row["added_pair_directions"]
    expected=np.linalg.norm(np.arange(1.,6.-k))
    assert np.isclose(row["lower_e2_ha"],expected)
    assert np.isclose(row["witness_e2_ha"],expected)
print("PASS: fixed-span append lower bound attains the diagonal oracle")
