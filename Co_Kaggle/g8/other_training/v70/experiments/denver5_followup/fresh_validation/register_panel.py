"""Pre-evaluation lock from original published V70 provenance and exogenous stock inputs only."""
from pathlib import Path
import datetime,hashlib,json,re,csv,statistics
root=Path('/tmp/v68-value-repo')
data=root/'Co_Kaggle/g8/competition_material/Data'
orig=Path('/tmp/v70-release/Co_Kaggle/g8/rl/v70')
out=Path('/tmp/v70-refix-lock')
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
w=data/'smart_buildings/training_scenarios'
regex=re.compile(r'building_train_\d+/(?:fairbanks|phoenix|atlanta|denver|singapore)_\d+')
old={}
for p in sorted(orig.rglob('*')):
 if p.is_file() and p.suffix in ('.md','.py','.json','.jsonl','.txt','.tsv','.gin'):
  for case in sorted(set(regex.findall(p.read_text(encoding='utf-8')))):
   old.setdefault(case,[]).append(str(p.relative_to(orig)))
all_cases=sorted(str(p.parent.relative_to(w)) for p in w.glob('*/*/config.gin'))
assert len(all_cases)==30
old_source_cases=sorted(set(all_cases)&set(old))
exclusions=sorted(set(all_cases)-set(old_source_cases))
P=['building_train_1/denver_7','building_train_5/phoenix_1','building_train_8/fairbanks_8','building_train_4/singapore_3']
S=['building_train_8/phoenix_4']
assert len(P)==len(set(P))==4 and set(P+S)<=set(exclusions)
assert len({s.split('/')[0] for s in P})==4
assert len({s.split('/')[1].split('_')[0] for s in P})==4
desc=dict(zip(P+S,[
    'Denver shoulder-season thermal transitions: same station family as previously failing pair, new exact layout/station/date.',
    'Dry mild-weather heating/cooling at layout5, formerly affected layout but independent city and season.',
    'Strong heating load, previously used layout8 but new Fairbanks station/date pair.',
    'Hot/humid cooling and negative-control for no-boiler-use behavior on layout4, unmeasured city pairing.',
    'Separate hot-dry stress row, deliberately excluded from primary mean; same layout8 as cold case, different climate/date.'
]))
def record(case):
 p=w/case;base=p/'config.gin';txt=base.read_text();f=lambda rx: re.search(rx,txt,re.M).group(1)
 start_dt=datetime.datetime.fromisoformat(f(r"^start_timestamp = '(.*?)'"))
 stop_dt=start_dt+datetime.timedelta(days=30)
 wf=data/f(r"^weather_csv_path = '(.*?)'")
 rows=[]
 with wf.open() as a:
  for row in csv.DictReader(a):
   t=datetime.datetime.strptime(row['Time'],'%Y%m%d-%H%M')
   if start_dt<=t<stop_dt:rows.append(float(row['TempC']))
 assert len(rows)==720
 files=[base,p/'config.yaml',p/'floor_plan.npy',p/'zone_map.npy',wf]
 occ_seed=re.search(r"(?m)^\s*seed\s*=",txt[txt.index('randomized_occupancy/RandomizedArrivalDepartureOccupancy:'):txt.index('SimulatorBuilding.simulator =')])
 assert occ_seed is None # pinned constructor default, not an override
 return dict(case=case,stock_start_config=start_dt.isoformat(' '),nominal_end_config=stop_dt.isoformat(' '),steps=8640,step_seconds=int(f(r'^time_step_sec = (\d+)')),convection_seed=int(f(r'^StochasticConvectionSimulator.seed = (\d+)')),occupancy_constructor_seed=17321,benchmark_np_python_seed=701613,
             stock_public_metadata={k:float(f(r'^'+k+r'\s*=\s*([\d.]+)')) for k in ('work_occupancy','heating_setpoint_day','cooling_setpoint_day','morning_start_hour','evening_start_hour','boiler_heating_rate','boiler_cooling_rate')},
             station_temperature_csv_nominal_hourly={ 'count':len(rows),'min_C':min(rows),'mean_C':statistics.mean(rows),'max_C':max(rows),'fraction_below_15C':sum(t<15 for t in rows)/len(rows),'fraction_above_26C':sum(t>26 for t in rows)/len(rows)},
             station_temp_definition='Exogenous CSV timestamps, nominal stock start to start+30 days (not observed plant state). Actual simulated timestamps are separately recorded.',
             reason=desc[case],input_sha256={str(x.relative_to(data)):sha(x) for x in files})
core={str(p.relative_to(data)):sha(p) for p in sorted((data/'smart_buildings').rglob('*.py'))}
core_sha=hashlib.sha256(json.dumps(core,sort_keys=True).encode()).hexdigest()
freeze=orig/'benchmark/execution_freeze.json'
f=json.loads(freeze.read_text())
origp=json.loads((orig/'benchmark/panel.json').read_text())
panel={'version':'V70-Denver-room-peak-postfix-v1','dev':['building_train_5/denver_3'],'prior_regression_suite':origp['holdout'],'holdout':P,'stress':S,
       'scope':'Fresh scenario-pair/date holdout with reused building/station identities; all four primary stock 8640-step paired episodes equal weighted. Extra hot-dry row is required separate stress, not in mean. Original panel is exposed diagnosis/regression only, not counted. No recalibration or case selection after corrected candidate freeze.'}
(out/'panel.json').write_text(json.dumps(panel,indent=2)+'\n')
m={'registration_timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'PRE-CANDIDATE / NO REVISION OUTCOMES OPENED / DO NOT LAUNCH UNTIL SINGLE REVISED NOTEBOOK FREEZE','panel_sha256':sha(out/'panel.json'),'simulator_revision':f['base_revision'],'simulator_source_tree_sha256':core_sha,'environment_sha256':f['environment_sha256'],'original_v70_freeze_sha256':sha(freeze),'original_panel_sha256':sha(orig/'benchmark/panel.json'),
   'baseline_hashes':{k:f[k] for k in ('v67_sha256','v68_sha256','v70_sha256')},'original_v70_final_comparison_sha256':sha(orig/'benchmark/locked_panel_v1/comparison.json'),
   'original_v70_case_names_conservatively_excluded':old_source_cases,
   'original_v70_case_citation_paths':{k:old[k] for k in old_source_cases},
   'unmentioned_stock_case_pairs':exclusions,
   'primary_cases':[record(k) for k in P],'stress_cases':[record(k) for k in S],
   'prior_diagnostic_cases':origp['holdout'],
   'fixed_selection_rationale':'No controller or simulator outcome inspected for selected pairs. Prior V70 research record scan excludes every mentioned full public scenario pair regardless of whether simulated. Four distinct reused layouts and four distinct reused station cities, stock dates, Denver transition, dry mild conditions in affected layout, strong heating and hot-humid cooling. Additional predeclared hot-dry stress checks general warm behavior; never included in primary mean. All new exact pairs unmentioned in original V70 archive; station and layout individually reused. Historical pre-V70 project exposure cannot be exhaustively excluded.'}
(out/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
print(json.dumps({'panel':panel,'panel_sha256':sha(out/'panel.json'),'manifest_sha256':sha(out/'manifest.json'),'core_sha256':core_sha,'conservatively_excluded_count':len(old_source_cases),'known_unused_pairs':len(exclusions),'cases':[{k:v for k,v in x.items() if k not in ('input_sha256','stock_public_metadata')} for x in m['primary_cases']+m['stress_cases']]},indent=2))
