"""Re-read raw and polished decimal coordinates for all comparisons, including true target."""
import argparse,hashlib,json
from pathlib import Path
from ..ultra_transfer.n74.audit import check
from .ports import PIN
def main():
 a=argparse.ArgumentParser();a.add_argument('dir',type=Path);a.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'));z=a.parse_args();d=z.dir
 data={p:(d/(p+'.json')).read_bytes() for p in ['receipt','shift_receipt','benchmark_receipt']}
 assert hashlib.sha256(z.baseline.read_bytes()).hexdigest()==PIN
 out={}
 for f,v in data.items():
  R=json.loads(v);rows=[]
  for k,r in enumerate(R):
   A={}
   for t,p in r['arms'].items():
    raw=check(p['raw']);fx=check(p['polished_witness'])
    assert fx['sides']==[float(x) for x in p['polished_sides']]
    assert raw['sides']==[float(x) for x in p['raw_sides']]
    A[t]=dict(n=p['n'],sides=fx['sides'],S13=p['S13_side'],delta=max(fx['sides'])-p['S13_side'])
   rows.append(dict(index=k,box=r['L'],validation=A))
  out[f]=dict(sha256=hashlib.sha256(v).hexdigest(),cases=rows)
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
