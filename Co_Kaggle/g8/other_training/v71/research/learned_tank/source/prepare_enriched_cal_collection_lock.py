"""Fresh ATL CAL metadata only on exact frozen primary e119 survival fit.
No simulator, no CAL outcome data, no Denver independent role access.
"""
from pathlib import Path
import argparse,hashlib,json
VIEW='3b3fa53e8e5bce5f0850f002145e1539f89ac13adb2e57253bb1c5bab0e7508a'
VIEW_LOCK='5ece4d6698587803e580b370966ce7a81dfac22250a9cc8ad1b3d186283036db'
PANEL='cadaef15a5ee6aedcd78edc055e77b62ed3b232a2fb238adf262a64cdd5451bc'
PANEL_LOCK='2b65a8458a3dc9b4a5850f0aa12bbb4e26ae04f79a0e3d6f44b82394444e42b1'
PARENT='e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
MODEL='4193cba2fefc7961017c26ce27ed3ca676ab41d5fe55cf9b32cbd6e84ab209d8'
DIAG='0fb62073453aa7c3e09ba472d7388a658c3bb20873b8a66efa77255514a7d86c'
FIT_LOCK='abe63ded80aabbfd43689c4a534a8b43ee6dc3b8535a08ece6d3015dc770cfe8'
IDS=tuple(f'tank-cal{i:02}' for i in range(1,5))
SOURCES={'collect_enriched_tank_cal.py':'56d9a7019bdde905605e84b5944e7635ac98ca5f40a1046bc5f441f0097756a8',
'tank_physical_capture.py':'20b4a20dafc19732dca152baf6db846b32c4e152170053c333d008d30a8f6f9c',
'features_physical.py':'4318204ad0ffa12773335c63d53ef9e2222797d4d3ab18b79bcf596f79ff8178',
'spec.py':'9493e016d4f9aaf5002789cb6eff040b1df39438eff7d9afab243d031a214334'}
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cal-view',type=Path,required=True);p.add_argument('--v71',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--fit-diagnostics',type=Path,required=True);p.add_argument('--fit-lock',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert not a.out.exists() and sha(a.cal_view)==VIEW and sha(a.v71)==PARENT and sha(a.model)==MODEL and sha(a.fit_diagnostics)==DIAG and sha(a.fit_lock)==FIT_LOCK
 m=json.loads(a.cal_view.read_text());assert m['kind']=='tank-forecast-development' and m['split']=='calibration' and m['view_lock_sha256']==VIEW_LOCK and m['parent_manifest_sha256']==PANEL and m['parent_manifest_lock']==PANEL_LOCK
 plans=m['plans'];assert tuple(sorted(q['id'] for q in plans))==IDS and all(q['split']=='calibration' and q['steps']==1728 and q['climate']=='atlanta' for q in plans)
 f=json.loads(a.model.read_text());assert f['reference_notebook_sha256']==PARENT and f['data_lock_sha256']==FIT_LOCK and f['predictor_FIT_gate']['predictor_FIT_gate'] and not f['calibration_accessed'] and not f['independent_accessed'] and not f['qualified_for_control'] and f['selected_family']=='main_tree'
 assert len({q['building_group'] for q in plans})==len({q['weather_strip'] for q in plans})==len(plans)
 for q in plans:
    for name,h in q['input_hashes'].items():assert sha(name)==h,(name,'locked input differs')
    assert sha(q['config_path'])==q['config_sha256']
 here=Path(__file__).resolve().parent
 for k,h in SOURCES.items():
    assert sha(here/k)==h,k;compile((here/k).read_text(),k,'exec')
 r=dict(scope='Fresh predeclared ATL synthetic CAL only on exact frozen e119 primary native-request survival FIT pass. Physical labels same passive capture and role pins only change; model family/weights frozen. One-time primary probability calibration separately approved. Actual heat and retention utility failed; do not calibrate/refit/deploy them. No independent role access.',reference_notebook_sha256=PARENT,panel_sha256=PANEL,panel_lock=PANEL_LOCK,view_sha256=VIEW,view_lock=VIEW_LOCK,cal_ids=list(IDS),total_steps=sum(q['steps'] for q in plans),total_room_ticks=sum(q['steps']*q['num_rooms'] for q in plans),sources=SOURCES,frozen_primary_model_sha256=MODEL,frozen_fit_diagnostics_sha256=DIAG,frozen_fit_lock_sha256=FIT_LOCK,plans=[dict(id=q['id'],climate=q['climate'],weather_strip=q['weather_strip'],building_group=q['building_group'],steps=q['steps'],room_count=q['num_rooms'],config_sha256=q['config_sha256']) for q in plans],capture_contract='record exact raw physical gateway observation, selected native/issued current action, physical solve pre/post t→t+5 min; existing reward meter interval t+5→t+10 separate; no native policy change or hidden occupancy truth.',
 calibration_protocol='One fixed positive-slope affine Platt calibration of selected model interval hazard logits, group weighted equal trajectory, ridge toward identity, no family/feature/threshold reselection. Bounded scipy optimizer. CDF remains monotone cumulative survival, report observed/censored risk sets, raw vs calibrated Brier/logloss, clock/native-like frozen comparisons, fixed reliabilities, early exact-lead misses/false alarms, per-group empirical sensitivity bounds (not statistical guarantee), restricted waiting timing. CAL descriptive, independent Denver only after explicit freeze and approval. No delivered heat/utility calibration.')
 a.out.write_text(json.dumps(r,indent=2));print('lock SHA',sha(a.out));print('steps',r['total_steps'],'roomticks',r['total_room_ticks'])
