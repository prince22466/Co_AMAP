"""Reconstruct the conditional-count model using the verified base and delta."""
from pathlib import Path
import numpy as np,hashlib,io,json,sys
p=Path(__file__).resolve().parent/'conditional';m=json.loads((p/'manifest.json').read_text())
b=Path(sys.argv[1]);o=Path(sys.argv[2]);assert not o.exists() and hashlib.sha256(b.read_bytes()).hexdigest()==m['base_model_sha256']
chunks=[]
for x in m['parts']:
 raw=(p/x['name']).read_bytes();assert len(raw)==x['bytes'] and hashlib.sha256(raw).hexdigest()==x['sha256'];chunks.append(raw)
raw=b''.join(chunks);assert hashlib.sha256(raw).hexdigest()==m['sha256']
d=dict(np.load(io.BytesIO(raw),allow_pickle=False));a=dict(np.load(b,allow_pickle=False))
for k,v in d.items():
 if k!='metadata':a[k]=v
a['metadata']=d['metadata'];np.savez_compressed(o,**a)
assert hashlib.sha256(o.read_bytes()).hexdigest()==m['merged_model_sha256'];print(o,m['merged_model_sha256'])
