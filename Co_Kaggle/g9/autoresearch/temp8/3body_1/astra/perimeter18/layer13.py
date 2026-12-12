import numpy as np,math,csv,json,pathlib,pandas as pd
from decimal import Decimal
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
# No n18 poses or search: 4 uprights on each side, 2 at the top, and 3 bottom
# diamonds, with the center one staggered inward by just under sqrt(2)-1.
L=4.943;e=2e-6;raw=[(x,L-.5-i*(1+e),0) for i in range(4) for x in [.5,L-.5]]+[(L/2+(i-.5)*(1+e),L-.5,0) for i in [0,1]];raw +=[(L/2+i*1.000025,math.sqrt(.5)+(0 if i else .41420),math.pi/4) for i in [-1,0,1]]
f=pathlib.Path('layer13.csv');np.savetxt(f,raw,fmt='%.17g',header='x,y,angle',comments='',delimiter=',');zs={}
for k in ['raw','round_trip','default']:
 rr=list(csv.DictReader(f.open())) if k=='raw' else pd.read_csv(f,float_precision='round_trip' if k=='round_trip' else None).astype(str).to_dict('records');_,_,s,why=metric(13,[dict(square_id=str(i),**r) for i,r in enumerate(rr)]);assert why=='ok',why;zs[k]=s
baseline=json.loads(pathlib.Path('receipt.json').read_text())['s13']['13'];zs['s13_same_count']=baseline;zs['raw_side_gain']=str(Decimal(baseline)-Decimal(zs['raw']));print(json.dumps(zs,indent=2))
