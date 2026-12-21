"""Check whether numerically tied pair proposals reconstruct the same molecule."""
import argparse, json
from pathlib import Path
import numpy as np
from quantized_pursuit import PairBasis

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("first",type=Path); p.add_argument("second",type=Path)
p.add_argument("--out",type=Path)
a=p.parse_args()
fs=[]; tables=[]
for path in (a.first,a.second):
    with np.load(path,allow_pickle=False) as d:
        r,b,c=d["w"].shape
        u=d["u"]; pair=PairBasis(u.shape[-1]); f=pair.feature(u)
        fs.append((d["w"].transpose(0,2,1)@f).reshape(r*c,-1))
        tables.append(d["actual"])
x,y=fs; dimension=x.shape[1]
v=0.
for i in range(0,dimension,128):
    deltas=x[:,i:i+128].T@x-y[:,i:i+128].T@y
    v+=np.vdot(deltas,deltas)
rows=dict(different_angle_word_rows=int(np.any(tables[0]!=tables[1],axis=1).sum()),
          packed_physical_gram_difference_ha=float(np.sqrt(v)))
s=json.dumps(rows,indent=2)+"\n"
if a.out:a.out.write_text(s)
print(s,end="")
