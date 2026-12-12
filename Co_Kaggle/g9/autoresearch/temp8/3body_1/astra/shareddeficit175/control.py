"""One group, one explicit count-preserving perturbation; nothing is fitted."""
import csv,io,sys,json,hashlib
from pathlib import Path
import pandas as pd
import mpmath as mp
from autoresearch.common.metric_v20 import evaluate_single_puzzle
iv=mp.iv;iv.dps=65;Q=iv.mpf
with open(sys.argv[1],'rb') as f:
 h=f.readline(); rec=[]
 for l in f:
  if l.split(b',',2)[1]==b'174':rec.append(l)
  if len(rec)==174:break
B=h+b''.join(rec);assert hashlib.sha256(B).hexdigest()=='847d709485d303554837bb3de5dd77c931d53cd113f9f2cc378ae72caacee311'
rows=list(csv.DictReader(io.StringIO(B.decode())));assert [int(r['square_id']) for r in rows]==list(range(174))
def score(B):
 out={}
 for name in ['literal','round_trip','default']:
  rr=list(csv.DictReader(io.StringIO(B.decode()))) if name=='literal' else pd.read_csv(io.BytesIO(B),float_precision=None if name=='default' else name).astype(str).to_dict('records')
  _,_,s,v=evaluate_single_puzzle(174,rr);assert v=='ok' and Q(s)<Q('13.7639')
  out[name]={'side':s,'status':v}
 return out
orig=score(B);caps=[]
for k,r in enumerate(rows):
 if r['angle']=='0.0' and r['x']==r['y'] and abs(Q(r['x']))>6:
  # About 2 degrees, specified as a reproducible decimal angle in radians.
  r['angle']='0.03490658503988659' if Q(r['x'])>0 else '-0.03490658503988659';caps.append((k,r['angle']))
assert len(caps)==2 and sum(1 for r in rows if r['angle']=='0.0')==156
for r in rows:
 a=Q(r['angle']);e=(abs(iv.cos(a))+abs(iv.sin(a)))/2
 assert abs(Q(r['x']))+e<Q('6.88195') and abs(Q(r['y']))+e<Q('6.88195')
s=io.StringIO();w=csv.DictWriter(s,fieldnames=rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows);B2=s.getvalue().encode()
if len(sys.argv)>2:Path(sys.argv[2]).write_bytes(B2)
print(json.dumps({'literal_original_source_sha256':hashlib.sha256(B).hexdigest(),'source_n174':orig,'cap_bearings_radians_by_original_id':caps,'fixture_sha256':hashlib.sha256(B2).hexdigest(),'positive_control_n174':score(B2),'composition':'16 unchanged non-upright source bar tiles, 156 unchanged upright bank tiles, 2 independently rotated true-square end caps; all centers unchanged','scope':'one less upright than the 175 hypothesis, not a 175 witness or a width improvement'},indent=2))
