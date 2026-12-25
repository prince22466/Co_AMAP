"""Fresh model-only evaluation panel, generated with no policy outcomes or labels.
Never change model or threshold using this panel. Distinct from existing CAL/acceptance.
"""
from pathlib import Path
import sys
src=Path(__file__).resolve().parent.parent/'scenario_generation';sys.path.insert(0,str(src));import generate_panel_v2 as G
repo=Path(sys.argv[2]).resolve();out=Path(sys.argv[1]).resolve();out.mkdir(parents=True,exist_ok=False);G.SCHEMA='v72-room-time-series-fresh-test/v1'
rows=(('ca-new01','calibration','atlanta_2',150,108,1,'rectangle','light_steel_frame',2,'mixed',(6,10,14,20)),('ca-new02','calibration','atlanta_5',140,114,2,'rectangle','medium_concrete',3,'light',(8,12,15,20)),('ca-new03','calibration','atlanta_8',144,102,1,'rectangle','heavy_masonry',2,'mixed',(7,10,13,18)))
data=G.init_repo(repo);plans=[]
for row in rows:
    plan=G.one_case(data,out,row);plans.append(dict(plan,steps=864));print(plan['id'],plan['num_rooms'],plan['climate_group'],flush=True)
assert {p['split'] for p in plans}=={'calibration'} and len({p['geometry_seed'] for p in plans})==len(plans)
manifest={'schema':G.SCHEMA,'kind':'occupancy','plans':plans,'generator_assets_sha256':G.official_assets(data),'purpose':'fresh model-only diagnostic after all candidate checkpoints and thresholds frozen; no fitting or threshold selection; corrected V71'};manifest['lock_sha256']=G.digest(manifest);G.atomic_json(out/'manifest.json',manifest)
view={'schema':'scenario-fold-view/v1','kind':'occupancy','split':'calibration','parent_manifest_lock':manifest['lock_sha256'],'parent_manifest_sha256':G.sha(out/'manifest.json'),'plans':plans};view['view_lock_sha256']=G.digest(view);G.atomic_json(out/'test.json',view);print('locked',G.sha(out/'test.json'),flush=True)
