import numpy as np
from canonical_oracle import entry_bound
d=entry_bound(np.diag([4.,3.,1.]),[(2,1,1)],1.01)
assert d['min_arbitrary_entries_to_gate']==2
assert d['rows'][0]['ordered_entry_cap']==2
assert d['rows'][0]['lower_E2_ha']==1.
assert d['minimum_canonical_total_rows_even_one_group']==2
print('PASS: hard-threshold oracle attains the diagonal fixture')
