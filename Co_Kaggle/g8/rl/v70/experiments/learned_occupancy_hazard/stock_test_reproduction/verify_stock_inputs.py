"""Metadata-only independent check of immutable source files for approved stock cases."""
from pathlib import Path
import hashlib,json,re
W=Path(__file__).parent
import os
REPO=Path(os.environ['CO_AMAP_REPO'])
D=REPO/'Co_Kaggle/g8/competition_material/Data'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
M='f0ac1316a454d5d0b7aa9f5b36f33aa9b7a932bff05dbf2894f347e5bdf07a95'
assert sha(W/'manifest.json')==M
m=json.load(open(W/'manifest.json'));rows=[]
assert sha(D/'smart_buildings/smart_control/simulator/randomized_arrival_departure_occupancy.py')==m['stock_seed_basis']['occupancy_seed_source_sha256']
for p in m['plans']:
 cfg=D/'smart_buildings/training_scenarios'/p['scenario']/'config.gin';c=cfg.read_text()
 for name,h in p['source_files_sha256'].items():assert sha(cfg.parent/name)==h
 path=re.search(r"(?m)^weather_csv_path = '([^']+)'",c).group(1)
 assert sha(D/path)==p['public_weather_csv_sha256']
 assert re.search(r"(?m)^start_timestamp = '([^']+)'",c).group(1)==p['start']
 assert int(re.search(r'(?m)^StochasticConvectionSimulator.seed = (\d+)',c).group(1))==p['convection_seed']
 assert p['stock_config_exact'] and p['config_overrides']==[]
 rows.append(dict(scenario=p['scenario'],stock_config_sha256=sha(cfg),weather_sha256=sha(D/path),all_source_metadata_hashes_verified=True))
out=dict(manifest_sha256=M,stock_input_checks=rows,no_simulation_or_labels_accessed=True)
(W/'metadata_input_verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
