"""New synthetic FIT-only panel; no old holdouts or outcome-based selection."""
from pathlib import Path
import sys,json,hashlib
src=Path(__file__).resolve().parent.parent/'scenario_generation';sys.path.insert(0,str(src))
import generate_panel_v2 as G
repo=Path(sys.argv[2]).resolve();out=Path(sys.argv[1]).resolve();out.mkdir(parents=True,exist_ok=False)
G.SCHEMA='v72-room-time-series-fresh-fit/v1'
rows=(('tr-new01','train','fairbanks_2',150,106,1,'rectangle','medium_concrete',2,'mixed',(6,10,14,20)),('tr-new02','train','fairbanks_5',138,114,2,'rectangle','heavy_masonry',3,'light',(8,12,15,20)),('tr-new03','train','phoenix_2',154,100,1,'rectangle','light_steel_frame',2,'mixed',(7,10,14,20)),('tr-new04','train','phoenix_6',140,106,2,'rectangle','medium_concrete',1,'shift',(6,9,13,17)),('tr-new05','train','singapore_3',148,104,1,'rectangle','curtain_wall',3,'mixed',(8,12,14,19)),('tr-new06','train','singapore_6',136,116,2,'rectangle','heavy_masonry',2,'light',(7,9,13,18)))
data=G.init_repo(repo);plans=[]
for row in rows:
    plan=G.one_case(data,out,row);plans.append(dict(plan,steps=1152));print(plan['id'],plan['num_rooms'],plan['climate_group'],flush=True)
assert {p['split'] for p in plans}=={'train'} and len({p['geometry_seed'] for p in plans})==len(plans)
manifest={'schema':G.SCHEMA,'kind':'occupancy','plans':plans,'generator_assets_sha256':G.official_assets(data),'purpose':'new FIT only for V72 room-arrival model; corrected V71; no CAL/acceptance labels'};manifest['lock_sha256']=G.digest(manifest);G.atomic_json(out/'manifest.json',manifest)
view={'schema':'scenario-fold-view/v1','kind':'occupancy','split':'train','parent_manifest_lock':manifest['lock_sha256'],'parent_manifest_sha256':G.sha(out/'manifest.json'),'plans':plans};view['view_lock_sha256']=G.digest(view);G.atomic_json(out/'train.json',view);print('locked',G.sha(out/'train.json'),flush=True)
