"""Non-training audit after decisions frozen. Never imported by gate.py or transfer.py."""
import csv,sys,json
from pathlib import Path
import numpy as np
rs=[r for r in csv.DictReader(open(sys.argv[1])) if int(r['n'])==41]
original=np.array([float(r['angle']) for r in rs])
out={}
for key in (91,206):
 rng=np.random.default_rng(key);rng.uniform(-.041,.041,(41,2));perm=rng.permutation(41)
 # Odd seed reflected x, even seed transposed x/y; either negates the bearing modulo 90 degrees.
 truth=(-original[perm]+np.pi/4)%(np.pi/2)-np.pi/4
 a=np.loadtxt(f'inferred_{key}.csv',delimiter=',')[:,2]
 err=abs((a-truth+np.pi/4)%(np.pi/2)-np.pi/4)*180/np.pi
 out[str(key)]=dict(count_within_half_degree=int((err<=.5).sum()),count_within_two_degrees=int((err<=2).sum()),median_error_degrees=float(np.median(err)),max_error_degrees=float(err.max()))
print(out);Path('posthoc.json').write_text(json.dumps(out,indent=2)+'\n')
