"""Metadata-only preparation of exact e119 supplemental FIT collector source lock.
No simulator or calibration/validation view/label access.
"""
from pathlib import Path
import argparse,hashlib,json
VIEW='8a2b174c2e07d12dcb17db6057778da7ade7b76206d5fdb9f2114e5e5aad3231'
VIEW_LOCK='69af8ec718f123b6738fe73d38d95082fe26682ee74a5e279b683e30de5e2bfb'
PARENT='e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
PANEL='cadaef15a5ee6aedcd78edc055e77b62ed3b232a2fb238adf262a64cdd5451bc'
PANEL_LOCK='2b65a8458a3dc9b4a5850f0aa12bbb4e26ae04f79a0e3d6f44b82394444e42b1'
IDS=tuple(f'tank-fit{i:02}' for i in range(1,12))
SOURCES={'collect_enriched_tank_fit.py':'df36f4a60895aba68dc469d35efadd4c4a18c30783bf23b304f91d1354ab9414',
'tank_physical_capture.py':'20b4a20dafc19732dca152baf6db846b32c4e152170053c333d008d30a8f6f9c',
'features_physical.py':'4318204ad0ffa12773335c63d53ef9e2222797d4d3ab18b79bcf596f79ff8178',
'spec.py':'9493e016d4f9aaf5002789cb6eff040b1df39438eff7d9afab243d031a214334'}
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train-view',type=Path,required=True);p.add_argument('--v71',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert not a.out.exists() and sha(a.train_view)==VIEW and sha(a.v71)==PARENT
 m=json.loads(a.train_view.read_text());assert m['kind']=='tank-forecast-development' and m['split']=='train' and m['view_lock_sha256']==VIEW_LOCK and m['parent_manifest_sha256']==PANEL and m['parent_manifest_lock']==PANEL_LOCK
 plans=m['plans'];assert tuple(sorted(q['id'] for q in plans))==IDS and all(q['split']=='train' and q['steps']==1728 for q in plans)
 assert len({q['building_group'] for q in plans})==len({q['weather_strip'] for q in plans})==len(plans)
 for q in plans:
    for name,h in q['input_hashes'].items():assert sha(name)==h,(name,'locked input differs')
    assert sha(q['config_path'])==q['config_sha256']
 here=Path(__file__).resolve().parent
 for k,h in SOURCES.items():
    assert sha(here/k)==h,k;compile((here/k).read_text(),k,'exec')
 r=dict(scope='Dedicated supplemental generated synthetic FIT only, no simulator launched by lock preparation. Native before mutation selected final actor and final actual issued full vectors, actual physical meter/coil labels offline separate, causal public T/tank/response/history only. No occupancy truth hook, CAL/independent roles unsupported.',reference_notebook_sha256=PARENT,panel_sha256=PANEL,panel_lock=PANEL_LOCK,view_sha256=VIEW,view_lock=VIEW_LOCK,fit_ids=list(IDS),total_steps=sum(q['steps'] for q in plans),total_room_ticks=sum(q['steps']*q['num_rooms'] for q in plans),sources=SOURCES,plans=[dict(id=q['id'],climate=q['climate'],weather_strip=q['weather_strip'],building_group=q['building_group'],steps=q['steps'],room_count=q['num_rooms'],config_sha256=q['config_sha256']) for q in plans],capture_contract='record exact decision t raw public observations and selected native + issued t action; actual physical solve pre/post t→t+5 min; existing reward meter interval t+5→t+10 as separate exact timestamp. Native requests vs solver delivered coil/meters distinct. Actual action at t available directly, no last-action censor except future survival horizon. Root approval needed before one/two initial workers.')
 a.out.write_text(json.dumps(r,indent=2));print('lock SHA',sha(a.out));print('steps',r['total_steps'],'roomticks',r['total_room_ticks'])
