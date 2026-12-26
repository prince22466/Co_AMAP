"""Derive local-only per-step instrumentation from the pinned live harness."""
from pathlib import Path
import hashlib,sys
p,o=map(Path,sys.argv[1:]);s=p.read_text();q=s.replace('HERE=Path(__file__).resolve().parent','HERE=Path('+repr(str(p.resolve()))+').parent')
q=q.replace('step_receipts=[];room_rows=[];', 'tap=[];step_receipts=[];room_rows=[];')
q=q.replace('for k,v in meter(info).items():meters[k]+=v', '''mm=meter(info)
                for k,v in mm.items():meters[k]+=v
                diag=getattr(policy.actor,'_v73_planner_diag',{})
                tap.append([*(mm[k] for k in ('compressor','fan','gas','pump','ashp')),float(-reward),*(terms[k] for k in ('energy','carbon','comfort')),int(diag.get('plant_shift_selected',0)),int(diag.get('plant_lead_ticks',0))])''');q=q.replace('report=stats.report(N)','np.savez_compressed(args.out.with_suffix(".private-meter-npz"),tick=tap)\n    report=stats.report(N)');assert s!=q and q.count('tap.append')==1;o.write_text(q)
