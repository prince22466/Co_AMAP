"""Reassemble verified numeric model bytes (no pickle, no data traces)."""
from pathlib import Path
import hashlib,json,sys
p=Path(__file__).resolve().parent/'models';m=json.loads((p/'manifest.json').read_text())
out=Path(sys.argv[1])if len(sys.argv)>1 else Path('models.npz')
if out.exists():raise FileExistsError(out)
h=hashlib.sha256()
with out.open('wb')as w:
 for v in m['parts']:
  f=p/v['name'];b=f.read_bytes();assert len(b)==v['bytes'] and hashlib.sha256(b).hexdigest()==v['sha256']
  w.write(b);h.update(b)
assert out.stat().st_size==m['bytes'] and h.hexdigest()==m['sha256'];print(out,h.hexdigest())
