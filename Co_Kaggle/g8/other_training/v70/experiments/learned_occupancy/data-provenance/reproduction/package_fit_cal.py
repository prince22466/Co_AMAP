"""Package reproducible fit+cal corpus, never include the sealed holdout."""
from pathlib import Path
import json,tarfile,hashlib
import os
HERE=Path(__file__).resolve().parent
W=Path(os.environ.get('OCCUPANCY_DATA_ROOT',str(HERE))).resolve()
rows=json.load((W/'data_index.json').open())
fitcal=[r for r in rows if r['split'] in ('train','validation')]
planned=sum(len([x for x in json.load(open(HERE/m))['plans'] if x['split'] in ('train','validation') and not x.get('defer')]) for m in ['manifest.json','manifest_augmentation.json','manifest_seasonal.json'])
assert len(fitcal)==planned,(len(fitcal),planned)
for r in fitcal:
 p=W/r['relative_data'];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
base=['README.md','collect.py','spec.py','features.py','register.py','register_aug.py','register_seasonal.py','manifest.json','manifest_augmentation.json','manifest_seasonal.json','validate_data.py','update_manifest.py','summarize_dataset.py','check_pristine_prefix.py','test_features.py','release_holdout.py','data_index.json','validation_progress.json','dataset_summary.json','example_nonempty.json','feature_validity_audit.json','fit_native_vacancy_stats.json','fit_only_lag_signal_multi.json','fit_diagnostics.py','pristine-train-building_train_1_phoenix_5-prefix.json','package_fit_cal.py']
archive=W/'occupancy_fit_cal_handoff.tar.gz'
with tarfile.open(archive,'w:gz') as f:
 for name in base:
  p=W/name if (W/name).is_file() and (name.endswith('.json') and not name.startswith('manifest')) else (HERE/name if (HERE/name).is_file() else W/name)
  if p.is_file():f.add(p,arcname=name)
 for p in (HERE/'executed_sources').glob('*.py'):f.add(p,arcname=str(p.relative_to(HERE)))
 for r in fitcal:
  d=W/r['relative_data'];loc=d.parent
  for p in (d,loc/'receipt.json',loc/'config.gin'):f.add(p,arcname=str(p.relative_to(W)))
print(json.dumps(dict(path=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),episodes=len(fitcal),labeled_roomticks=sum(r['roomticks'] for r in fitcal),holdout_included=False),indent=2))
