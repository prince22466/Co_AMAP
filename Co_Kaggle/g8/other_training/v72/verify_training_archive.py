"""Verify byte-exact synthetic FIT/CAL archive without opening NPZ labels."""
import argparse,hashlib,json,zipfile
from pathlib import Path
FIT={f'tr{i:02}' for i in range(1,10)}|{'tr-transfer01','tr-transfer02','tr-transfer03'}
CAL={f'ca{i:02}' for i in range(1,4)}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--index',type=Path,required=True);a=p.parse_args();h=lambda b:hashlib.sha256(b).hexdigest();index=json.loads(a.index.read_text());assert h(a.archive.read_bytes())==index['archive_sha256']
 with zipfile.ZipFile(a.archive) as z:
  m=json.loads(z.read('training_data_index.json'));assert {k:v for k,v in index.items() if k not in ('archive_sha256','archive_bytes')}==m
  rows=m['records'];assert {q['scenario']['id'] for q in rows}==FIT|CAL and len(rows)==15
  names={'training_data_index.json'}|{q['relative_npz'] for q in rows};assert set(z.namelist())==names and len(z.namelist())==16
  for q in rows:
   ident=q['scenario']['id'];assert q['relative_npz']==f'episodes/{ident}/data.npz' and q['scenario']['split']==('train' if ident in FIT else 'calibration');assert h(z.read(q['relative_npz']))==q['data_sha256']
 print('15 exact synthetic FIT/CAL NPZ verified; no heldout members; NPZ label arrays not loaded')
if __name__=='__main__':main()
