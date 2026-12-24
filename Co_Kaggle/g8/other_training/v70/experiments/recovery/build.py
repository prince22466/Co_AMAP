"""Inject exactly one isolated experimental actor into an unmodified V68 notebook."""
import argparse, json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('base',type=Path);p.add_argument('method',choices=('overlay','econ','timing'));p.add_argument('output',type=Path)
a=p.parse_args()
if a.base.resolve()==a.output.resolve():p.error('Refusing to overwrite base notebook')
nb=json.loads(a.base.read_text())
cells=[c for c in nb['cells'] if c.get('cell_type')=='code' and 'class TransferPolicy(' in ''.join(c['source'])]
if len(cells)!=1:raise ValueError('Expected exactly one V68 TransferPolicy code cell')
src=''.join(cells[0]['source'])
if 'def _jr_low(' in src:raise ValueError('Refusing to stack one experimental arm on another')
cells[0]['source']=(src+'\n\n'+Path(__file__).with_name(a.method+'.py').read_text()).splitlines(keepends=True)
a.output.write_text(json.dumps(nb))
