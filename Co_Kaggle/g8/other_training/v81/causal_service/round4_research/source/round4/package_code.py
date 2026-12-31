import json,zipfile,hashlib
from pathlib import Path
r=Path(__file__).parent.parent.resolve();files=[]
def add(p,name=None):
 if p.is_file():files.append((p,name or str(p.relative_to(r))))
for p in sorted((r/'round4').glob('*.py')):add(p)
for p in sorted((r/'round4').glob('*.json')):
 if p.name not in ('previous_compute.json','compute_receipt.json','compute_revised.json') and p.stat().st_size<1000000:add(p)
# Repro instructions + exact causal notebooks; oracle separated.
add(r/'round4/REPRODUCE.md');add(r/'round4/CONTROL_FORMULATION.md');add(r/'round4/TRAJECTORY_GENERATOR.md')
for name in ['V84_flow_conf.ipynb','V84_flow_tier.ipynb','round3/flow_conf.json','round3/flow_tier_open.json']:add(r/name)
for p in sorted(r.glob('V85*.ipynb')):add(p,'offline_oracle/'+p.name if 'ORACLE' in p.name else p.name)
for p in sorted(r.glob('run_round4*.py')):add(p,'offline_oracle/'+p.name if 'oracle' in p.name else p.name)
for p in sorted(r.glob('launch*round4*.sh')):add(p,'offline_oracle/'+p.name if 'oracle' in p.name else p.name)
for p in sorted((r/'round4').glob('rom_fit*.npz')):add(p)
for p in sorted((r/'round4').glob('trajectory_motif*_model.npz')):add(p)
# Tested original V84 helpers and model artifacts already in prior release;
# include matching snapshots for direct dependencies.
for f in ['flow_occupancy.py','pulse_context.py','hybrid_context.py','diff_observer.py','rom_context.py','rom_live.py','rom_highpass.py','heat_signature.py','pulse_filter.py','pulse_features.py','opening_prior_runtime.py','round3/pulse_event.joblib','round3/diff_rom.npz','round3/diff_rom_receipt.json','heat_head/heat.joblib','opening_prior/model.joblib']:
 add(r/f)
manifest={n:hashlib.sha256(p.read_bytes()).hexdigest()for p,n in files}
archive=r/'V85_round4_code.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5)as z:
 for p,n in files:z.write(p,n)
 z.writestr('MANIFEST.sha256.json',json.dumps(manifest,indent=2))
with zipfile.ZipFile(archive)as z:assert z.testzip()is None
print('code',archive.stat().st_size,len(files),flush=True)
