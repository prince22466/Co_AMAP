"""Summarize paired official-gateway trial receipts, checking occupancy and inputs."""
import glob,json,sys
from pathlib import Path
w=Path(__file__).parent
records={}
for p in (w/'runs').glob('*/receipt.json'):
 d=json.loads(p.read_text());name=p.parent.name
 case, version, n = name.split('-'); records[case,version,n]=p,d
for (case,version,n),(p,b) in sorted(records.items()):
 if version in ('v67','v68') or (case,'v68',n) not in records:continue
 base_path,a=records[case,'v68',n]
 assert all(a[k]==b[k] for k in ('steps','scenario','seed','date','config_sha','occ'))
 ah,bh=[json.loads((x.parent/'actions.json').read_text()) for x in (base_path,p)]
 dt=sum(x!=y for x,y in zip(ah,bh));first=next((i for i,(x,y) in enumerate(zip(ah,bh)) if x!=y),None)
 def pct(k,dd=None):
  x,y= (a[k],b[k]) if dd is None else (a[dd][k],b[dd][k])
  return (100*(y/x-1) if x>0 else None)
 print(json.dumps(dict(case=case,version=version,steps=n,loss_before=a['loss_mean'],loss_after=b['loss_mean'],loss_pct=pct('loss_mean'),weighted_change_pct={k:pct(k,'parts_sum') for k in a['parts_sum']},meter_change_kWh={k:b['meters'][k]-a['meters'][k] for k in a['meters']},room_before=a['rooms'],room_after=b['rooms'],changed_ticks=dt,first_changed_tick=first,extra={k:v for k,v in b['decisions'].items() if k.startswith('v70')},matched_occupancy=True)))
