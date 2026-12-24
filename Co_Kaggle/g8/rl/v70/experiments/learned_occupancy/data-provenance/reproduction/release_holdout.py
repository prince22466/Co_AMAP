"""Release preregistered held-out test data only after explicit root/model freeze."""
import argparse,hashlib,json,shutil
from pathlib import Path
import os
HERE=Path(__file__).resolve().parent
W=Path(os.environ.get('OCCUPANCY_DATA_ROOT',str(HERE))).resolve()
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--freeze-receipt',type=Path,required=True,help='Immutable model freeze receipt created *before* heldout evaluation; include architecture/weights hashes and calibrated thresholds.');a.add_argument('--confirm-frozen-for-single-evaluation',action='store_true',required=True);v=a.parse_args()
 assert v.freeze_receipt.is_file()
 m=json.load((HERE/'manifest.json').open());plans=[p for p in m['plans'] if p['split']=='holdout'];assert len(plans)==1
 for p in plans:
  src=W/'sealed_holdout'/p['id'];dst=W/'episodes'/p['id'];assert not dst.exists()
  d=json.load((src/'receipt.json').open());assert d['plan']==p and d['steps']==p['steps'] and sha(src/'data.npz')==d['data_sha256']
  # Copy only after verified operator/model-lead freeze; permission remains with root.
  shutil.copytree(src,dst)
  (dst/'release.json').write_text(json.dumps(dict(model_freeze_receipt_sha256=sha(v.freeze_receipt),data_sha256=sha(dst/'data.npz'),manifest_sha256=sha(HERE/'manifest.json'),scope='One frozen model evaluation only. Never tune or refit on this episode.'),indent=2))
if __name__=='__main__':main()
