"""One-way receipt index for completed episodes; no test feature/label inspection required."""
import hashlib,json
from pathlib import Path
import os
HERE=Path(__file__).resolve().parent
w=Path(os.environ.get('OCCUPANCY_DATA_ROOT',str(HERE))).resolve()
rows=[]
for mf in ('manifest.json','manifest_augmentation.json','manifest_seasonal.json'):
 m=json.load((HERE/mf).open())
 for p in m['plans']:
  if p.get('defer') or p['split']=='holdout':continue
  result=w/'episodes'/p['id'];f=result/'receipt.json'
  if f.exists():
   d=json.load(f.open());assert hashlib.sha256((result/'data.npz').read_bytes()).hexdigest()==d['data_sha256']
   rows.append(dict(manifest=mf,id=p['id'],split=p['split'],scenario=p['scenario'],steps=d['steps'],rooms=d['num_rooms'],roomticks=d['num_room_ticks'],relative_data=f'episodes/{p["id"]}/data.npz',sha256=d['data_sha256'],provenance=p.get('provenance','public_training_stock_plant')))
dest=w/'data_index.json';tmp=w/'data_index.tmp';tmp.write_text(json.dumps(rows,indent=2));tmp.replace(dest)
print(f"{len(rows)} completed cases, {sum(x['roomticks'] for x in rows)} labeled room ticks")
