"""Append exact independent tank-retention experiment to a pinned V68 notebook."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args();assert hashlib.sha256(a.source.read_bytes()).hexdigest()=='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e'
doc=json.loads(a.source.read_text());cells=[c for c in doc['cells'] if c.get('cell_type')=='code' and 'class TransferPolicy(' in ''.join(c['source'])];assert len(cells)==1
source=''.join(cells[0]['source'])+'\n\n'+Path(__file__).with_name('tank_hold.py').read_text();compile(source,'v70-tank-retain','exec');cells[0]['source']=source.splitlines(keepends=True);a.out.write_text(json.dumps(doc,ensure_ascii=False,indent=1)+'\n');print(hashlib.sha256(a.out.read_bytes()).hexdigest())
