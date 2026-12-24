"""Rebuild one cold-side research notebook from the pinned V68. Not promotion code."""
import argparse,hashlib,json
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('variant',choices=['pulse','coast','coast2','coast3','reset']);p.add_argument('output',type=Path);a=p.parse_args()
 if hashlib.sha256(a.source.read_bytes()).hexdigest()!='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e':
  raise ValueError('baseline must match the study, do not overwrite or patch another V68')
 if a.output.exists():raise FileExistsError(a.output)
 nb=json.loads(a.source.read_text())
 cells=[c for c in nb['cells'] if c['cell_type']=='code' and 'class TransferPolicy(' in ''.join(c['source'])]
 if len(cells)!=1:raise ValueError('ambiguous controller cell')
 cell=cells[0];code=''.join(cell['source'])
 if a.variant in {'coast2','coast3'}:
  target='        if forecast_risk:\n            key = "forecast_handled_by_mpc"'
  if code.count(target)!=1:raise ValueError('dispatch hook missing')
  code=code.replace(target,'        if getattr(self,"_v70_selected",None) is not None:\n            best_idx=self._v70_selected\n\n'+target)
 if a.variant=='coast3':
  target='        label = labels[best_idx]\n'
  if code.count(target)!=1:raise ValueError('pulse credit hook missing')
  code=code.replace(target,target+'        if label.startswith("heat_coast_"):\n            self._v70_enrol=int(label.rsplit("_",1)[1])\n')
 cell['source']=(code+'\n\n'+(Path(__file__).parent/(a.variant+'.py')).read_text()).splitlines(keepends=True)
 a.output.write_text(json.dumps(nb))
if __name__=='__main__':main()
