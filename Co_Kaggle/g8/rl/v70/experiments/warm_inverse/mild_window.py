import os
"""Prespecify a reproducible spring decision window solely from outdoor weather, never any policy score."""
import csv,datetime as dt,json,hashlib
from pathlib import Path
src=Path(os.environ['CO_AMAP_ROOT'])/'Co_Kaggle/g8/competition_material/Data/smart_buildings/weather/csv/atlanta.csv'
rows={dt.datetime.strptime(r['Time'],'%Y%m%d-%H%M'):float(r['TempC']) for r in csv.DictReader(src.open())}
# Earliest Mon-Tue-Wed spring 06:00 start: unambiguous workdays, 36h, >=60% of occupied
# (06–19) hours in the 285–295 K passive-mixing region, at least one daytime hour >20 C
# to allow a cooling load, and all unoccupied hours above freezing.
for di in range(92):
 t=dt.datetime(2023,3,1,6)+dt.timedelta(days=di)
 if t.weekday()>2 or (t.month,t.day) in [(4,3),(4,4),(4,5)]:continue
 w=[(t+dt.timedelta(hours=i),rows[t+dt.timedelta(hours=i)]) for i in range(36)]
 occ=[v for ts,v in w if 6<=ts.hour<19];night=[v for ts,v in w if not 6<=ts.hour<19]
 mild=[v for v in occ if 285<=v+273.15<=295]
 if len(mild)>=.60*len(occ) and max(occ)>20 and min(night)>0:
  pre=dict(case='a7mild',scenario='building_train_7/atlanta_8',start=t.strftime('%Y-%m-%d %H:%M'),steps=432,
      seed=440031,weather_csv_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),weather_only=True,
      occupied_hour_count=len(occ),occupied_hours_285_295K=len(mild),outdoor_36h_C=[min(v for _,v in w),max(v for _,v in w)],eligible_fraction=len(mild)/len(occ),
      note='Earliest 2023 Mar–May Mon–Wed start meeting fixed thermal-support criterion; excludes Apr 3/4/5. Not a random evaluation or official split.')
  print(json.dumps(pre,indent=2));break
else:raise RuntimeError('No matching window')
