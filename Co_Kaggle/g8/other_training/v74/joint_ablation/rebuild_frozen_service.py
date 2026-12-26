"""Reproduce the first tested marginal-service candidate exactly from V73."""
import sys,json,hashlib
from pathlib import Path
assert len(sys.argv)==3,'Usage: rebuild_frozen_service.py PARENT OUTPUT'
p,o=map(Path,sys.argv[1:]);s=Path(__file__).with_name('frozen_service_cell_suffix.py')
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(p)=='fad90ee364ac35ef9a73a31cf62d03eea8a44a9da67902b1cb5e83ee34640ae2'
a=json.loads(p.read_bytes()); c=a['cells'][1]
src=''.join(c['source'])+'\n\n'+s.read_text()
compile(src,'<v74-service>','exec');c['source']=src.splitlines(keepends=True)
for c in a['cells']:
    if c.get('cell_type')=='code': c['execution_count']=None;c['outputs']=[]
o.write_text(json.dumps(a,indent=1,ensure_ascii=False)+'\n')
assert sha(o)=='b7a8abbd289175e4b3a6baf065b2a03c0e427a03a2b29416bb61b6b58ba0a56c'
