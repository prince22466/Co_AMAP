"""Re-read every actual decimal raw/optimized witness, compare at its own count."""
import argparse,hashlib,json
from pathlib import Path
from ..ultra_transfer.n74.audit import check
from .ladders import PIN
def get(z,path=''):
 if isinstance(z,dict):
  if z.get('raw_witness'):
   yield path,z
   return
  for k,v in z.items():yield from get(v,path+'/'+str(k))
 if isinstance(z,list):
  for i,v in enumerate(z):yield from get(v,path+'/'+str(i))
def main():
 a=argparse.ArgumentParser();a.add_argument('dir',type=Path);a.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'));z=a.parse_args();d=z.dir
 D={k:(d/(k+'.json')).read_bytes() for k in ['receipt','minsize','smallstep','aspect']}
 assert hashlib.sha256(z.baseline.read_bytes()).hexdigest()==PIN
 out={}
 for name,v in D.items():
  rs=[]
  for p0,t in get(json.loads(v)):
   a=check(t['raw_witness']);assert a['sides']==[float(x) for x in t['raw']]
   b=check(t['polished_witness']) if t.get('polished_witness') and t.get('polished_routes') else None
   if b is not None:assert b['sides']==[float(x) for x in t['polished_routes']]
   rs.append(dict(path=p0,raw=a,polished=b))
  out[name]=dict(input_sha256=hashlib.sha256(v).hexdigest(),validated_count=len(rs),outcomes=rs)
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
