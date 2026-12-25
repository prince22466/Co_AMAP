"""Freeze and materialize generated public HVAC scenario folds.

The generator never opens competition evaluation_scenarios, scores policies,
fits models or observes per-room labels. Generated config changes only physical
building/weather, occupant windows/capacities/model and isolated RNG seeds.
Official comfort, action limits and reward remain default. V72 prefix and V73
full plans use separate frozen step budgets over the same documented configs.
"""
from pathlib import Path
from datetime import datetime,timedelta
from collections import defaultdict
import argparse, csv, hashlib, json, os, random, re, sys, tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
SCHEMA='v72-v73-generated-panel/v2'
NATIVE="randomized_occupancy/RandomizedArrivalDepartureOccupancy"
ALLOWED_STATION={"train":{"fairbanks","phoenix","singapore"},
                 "calibration":{"atlanta"},"acceptance":{"denver"}}
# Immutable plan order; weather groups, entire geometry and occupancy profile
# groups are disjoint across fit/cal/validation. Smoke is isolated, not data.
# id,split,weather,width,height,floors,shape,construction,cap,occupancy_model,
# (arrival_early,arrival_late,departure_early,departure_late)
ROWS=(
 ("tr01","train","fairbanks_1",136,108,1,"rectangle","heavy_masonry",1,"stock",(6,12,13,19)),
 ("tr02","train","phoenix_4",142,98,1,"rectangle","light_steel_frame",2,"shift",(7,11,14,18)),
 ("tr03","train","singapore_2",132,108,1,"rectangle","curtain_wall",3,"light",(6,10,15,19)),
 ("tr04","train","fairbanks_6",146,112,2,"rectangle","medium_concrete",2,"light",(7,10,14,19)),
 ("tr05","train","phoenix_1",134,104,1,"rectangle","heavy_masonry",3,"stock",(6,12,13,19)),
 ("tr06","train","singapore_5",140,112,2,"rectangle","light_steel_frame",1,"shift",(8,12,15,19)),
 ("tr07","train","fairbanks_8",138,100,1,"rectangle","light_steel_frame",2,"mixed",(6,9,14,18)),
 ("tr08","train","phoenix_7",148,112,1,"rectangle","curtain_wall",2,"mixed",(7,12,15,19)),
 ("tr09","train","singapore_8",146,94,1,"rectangle","medium_concrete",2,"mixed",(8,11,14,19)),
 ("ca01","calibration","atlanta_1",130,98,1,"rectangle","heavy_masonry",1,"shift",(6,11,13,18)),
 ("ca02","calibration","atlanta_4",142,108,1,"rectangle","light_steel_frame",3,"light",(8,10,15,18)),
 ("ca03","calibration","atlanta_7",152,110,1,"rectangle","medium_concrete",2,"mixed",(7,11,13,19)),
 ("va01","acceptance","denver_2",154,104,1,"rectangle","curtain_wall",2,"shift",(6,10,13,17)),
 ("va02","acceptance","denver_5",144,116,2,"rectangle","heavy_masonry",3,"light",(8,11,15,18)),
 ("va03","acceptance","denver_8",156,110,1,"rectangle","light_steel_frame",2,"mixed",(7,10,13,18)),
 ("smoke","smoke","fairbanks_3",110,86,1,"rectangle","medium_concrete",2,"mixed",(6,11,14,18)),
)
FOLDS={"train":4,"calibration":3,"acceptance":30,"smoke":1}
OCCUPANCY_DAYS={"train":4,"calibration":3,"acceptance":3,"smoke":1}
COMFORT_WINDOWS=(294.,297.,289.,298.)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def stable_seed(kind,ident,attempt=0):return int.from_bytes(hashlib.sha256(f"{SCHEMA}|{kind}|{ident}|{attempt}".encode()).digest()[:4],"big")
def check(condition,msg):
    if not condition:raise ValueError(msg)
def replace_once(text,before,after):
    check(text.count(before)==1,f"Expected one occurrence: {before!r}")
    return text.replace(before,after,1)
def line_replace(text,key,new):
    pat=rf"(?m)^{re.escape(key)}\s*=.*$"
    text,n=re.subn(pat,lambda _:f"{key} = {new}",text)
    check(n==1,f"Expected one {key} binding, got {n}")
    return text
def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
    os.replace(tmp,path)
def init_repo(repo):
    repo=repo.resolve();data=repo/'Co_Kaggle/g8/competition_material/Data'
    check((data/'smart_buildings/weather').is_dir(),"Official simulator data missing")
    sys.path[:0]=[str(HERE),str(repo),str(data)]
    return data
def official_assets(data):
    base=data/'smart_buildings/smart_control'
    paths=[base/'utils/scenario_generator.py',base/'utils/floor_generator.py',
           base/'simulator/randomized_arrival_departure_occupancy.py',base/'simulator/stochastic_occupancy.py',
           base/'simulator/stochastic_convection_simulator.py',base/'reward/energy_scale.py',
           data/'smart_buildings/evaluate.py',Path(__file__).resolve(),HERE/'v72_scenario_occupancy.py']
    return {str(p.resolve()):sha(p) for p in paths}

def room_areas(generated):
    labels,_=generated['bsp'].get_room_labels()
    a=np.bincount(np.asarray(labels).ravel())
    areas={f"room_{i}":round(float(count)*.04,3) for i,count in enumerate(a) if i and count}
    ahu_rooms={q for groups in generated['ahu_assignments'] for q in groups}
    # The official assignment is a list of room-id lists; verify against actual labels.
    check(set(areas)==ahu_rooms, f"Room map/assignment mismatch: {set(areas)^ahu_rooms}")
    check(min(areas.values())>=20.,"Illegal tiny room")
    return areas

def mixed_caps(areas,seed):
    # Simulation-only density draw: approximate 9–18 m²/person, at most
    # five. This is a declared augmentation, not a learned/action-time rule.
    rng=random.Random(seed)
    capacities={}
    for room,area in sorted(areas.items()):
        density=rng.uniform(9.,18.)
        capacities[room]=rng.randint(1,max(1,min(5,int(area/density))))
    # Draw independently which rooms have lunch/re-entry, from a separate seed.
    lunch_rng=random.Random(seed^0x24B357C9)
    lunch=tuple(room for room in sorted(areas) if lunch_rng.random()<.5)
    return capacities,lunch

def occupancy_config(text,model,bounds,occ_seed,conv_seed,areas,ident):
    for key,value in zip(('earliest_expected_arrival_hour','latest_expected_arrival_hour',
                          'earliest_expected_departure_hour','latest_expected_departure_hour'),bounds):
        text=line_replace(text,key,value)
    text=line_replace(text,'StochasticConvectionSimulator.seed',conv_seed)
    before=f"{NATIVE}:"
    if model=='light':
        new="lightswitch/LIGHTSWITCHOccupancy"
        text="import smart_buildings.smart_control.simulator.stochastic_occupancy\n"+text
    elif model=='mixed':
        new="mixed/HeterogeneousPublicOccupancy"
        text="import v72_scenario_occupancy\n"+text
    else:new=NATIVE
    text=replace_once(text,before,f"{new}:")
    text=replace_once(text,f"SimulatorBuilding.occupancy = @{NATIVE}()",f"SimulatorBuilding.occupancy = @{new}()")
    # Replace only the named occupancy block, leaving underlying simulator,
    # schedule, meter, normalizers, reward and action constraints unmodified.
    pat=rf"(?ms)^({re.escape(new)}:\n.*?)(\n\nSimulatorBuilding\.simulator)"
    match=re.search(pat,text);check(match is not None,"Official occupancy block not found")
    block=match.group(1)
    check("  time_zone = %time_zone" in block,"Missing time-zone binding")
    block+="\n  seed = "+str(occ_seed)
    capmap=None;lunch=None
    if model=='light':
        block+="\n  lunch_start_hour = 11\n  lunch_end_hour = 12"
    elif model=='mixed':
        capmap,lunch=mixed_caps(areas,stable_seed('density',ident))
        block=replace_once(block,"  zone_assignment = %work_occupancy",f"  zone_assignment = {capmap!r}")
        block+="\n  lunch_zones = "+repr(list(lunch))+"\n  lunch_start_hour = 11\n  lunch_end_hour = 12"
    text=text[:match.start(1)]+block+text[match.end(1):]
    return text,capmap,lunch

def validate_constant_contract(config,G):
    # Do not silently let new simulator defaults or overrides change scoring.
    s=config.setpoint_schedule
    check((s.heating_setpoint_day,s.cooling_setpoint_day,s.heating_setpoint_night,s.cooling_setpoint_night)==COMFORT_WINDOWS,"Comfort defaults changed")
    check((s.morning_start_hour,s.evening_start_hour)==(6,19),"Comfort schedule changed")
    r=config.reward
    check((r.productivity_weight,r.energy_cost_weight,r.carbon_emission_weight)==(.6,.2,.2),"Reward weights changed")
    check(config.simulation.time_step_sec==300,"Invalid timestep")

def one_case(data,out,row):
    from smart_buildings.smart_control.utils import scenario_generator as G
    ident,split,strip,width,height,floors,shape,construction,cap,model,bounds=row
    station=strip.rsplit('_',1)[0]
    check(split=='smoke' or station in ALLOWED_STATION[split],"Invalid climate fold")
    weather_yaml=data/'smart_buildings/weather'/f'{strip}.yaml'
    weather=G.load_weather_config(str(weather_yaml))
    base_start=datetime.strptime(weather.start_timestamp,"%Y-%m-%d %H:%M")
    # Fit/cal prefixes begin on the next local Monday, not Sunday; remain
    # wholly inside their original 30-day recorded weather strip.
    start=base_start+timedelta(days=(1 if split in ('train','calibration','smoke') else 0))
    weather.start_timestamp=start.strftime("%Y-%m-%d %H:%M")
    cfg=G.ScenarioConfig(name=ident,output_base_dir=str(out),write_metrics_dir=False,
          floor_plan=G.FloorPlanConfig(width=width,height=height,num_floors=floors,
                min_room_size=24,max_room_size=35,building_shape=shape),
          ahu=G.AHUConfig(num_ahus=1,max_zones_per_ahu=10),
          construction=construction,weather=weather,
          simulation=G.SimulationConfig(start_timestamp=weather.start_timestamp,
                num_days_in_episode=FOLDS[split],occupants_per_zone=cap))
    validate_constant_contract(cfg,G)
    rejects=[]
    for attempt in range(8):
        cfg.seed=stable_seed('geometry',ident,attempt)
        try:
            generated=G.generate_scenario_from_config(cfg);areas=room_areas(generated)
            if split!='smoke' and len(areas)<5:
                rejects.append({'seed':cfg.seed,'reason':'predeclared structural capacity: fewer than five rooms'});continue
            break
        except ValueError as exc:
            # Only structural geometry rejection (official minimum area) may
            # select another predeclared seed; no outcome/energy data consulted.
            if 'minimum floor area' not in str(exc):raise
            rejects.append({'seed':cfg.seed,'reason':str(exc)})
    else:raise ValueError(f"No valid predeclared geometry seeds for {ident}: {rejects}")
    p=Path(generated['gin_config_path'])
    before=p.read_text();before_sha=sha(p)
    occ_seed=stable_seed('occupancy',ident);conv_seed=stable_seed('convection',ident)
    after,capmap,lunch=occupancy_config(before,model,bounds,occ_seed,conv_seed,areas,ident)
    p.write_text(after)
    occ_kind=("stock_randomized" if model=='stock' else "shifted_randomized" if model=='shift' else
              "official_lightswitch" if model=='light' else "public_mixed_heterogeneous")
    plan_dir=p.parent
    weather_csv=(Path(G.WEATHER_DIR)/weather.weather_csv).resolve()
    check(weather_csv.is_file() and station in weather_csv.stem,"Weather provenance mismatch")
    # Hourly coverage check independent of values/score; ensure simulator never
    # requests out-of-file dates (interpolation needs adjacent hourly samples).
    with weather_csv.open(newline="") as f:
        ts=[datetime.strptime(r['Time'],'%Y%m%d-%H%M') for r in csv.DictReader(f)]
    end=start+timedelta(days=FOLDS[split])
    tset=set(ts)
    hour=start.replace(minute=0,second=0,microsecond=0)
    while hour<=end+timedelta(hours=1):
        check(hour in tset,f"Missing recorded weather hour: {weather_csv.name} {hour}")
        hour+=timedelta(hours=1)
    assets=[p,p.parent/'config.yaml',p.parent/'floor_plan.npy',p.parent/'zone_map.npy',weather_yaml,weather_csv]
    if model=='mixed':assets.append(HERE/'v72_scenario_occupancy.py')
    asset_sha={str(q.resolve()):sha(q) for q in assets}
    plan={'id':ident,'split':split,'scenario':ident,'building_group':ident,
          'geometry_id':ident,'geometry_seed':cfg.seed,'failed_geometry_attempts':rejects,
          'climate_group':station,'climate':station,'weather_group':station,'weather_strip':strip,
          'weather_preset_path':str(weather_yaml),'weather_csv_path':str(weather_csv),
          'strip_start':base_start.isoformat(),'strip_end':(base_start+timedelta(days=30)).isoformat(),
          'start':start.isoformat(),'end':end.isoformat(),'steps':12 if split=='smoke' else FOLDS[split]*288,
          'occupancy_steps':12 if split=='smoke' else OCCUPANCY_DAYS[split]*288,
          'seed':stable_seed('process',ident),'occupancy_seed':occ_seed,'convection_seed':conv_seed,
          'config_path':str(p.resolve()),'config_sha256':sha(p),'unmodified_generator_gin_sha256':before_sha,
          'data_root':str(data),'building_metadata_dir':str(plan_dir.resolve()),
          'generator_module_dir':str(HERE) if model=='mixed' else None,
          'input_sha256':asset_sha,'input_hashes':asset_sha, 'geometry_hash':sha(plan_dir/'floor_plan.npy'),
          'zone_map_hash':sha(plan_dir/'zone_map.npy'),'num_rooms':int(generated['num_rooms']),
          'num_ahus':int(generated['num_ahus']),'floor_plan_cells':{'width':width,'height':height,'floors':floors},
          'construction':construction,'minimum_room_area_m2':min(areas.values()),'maximum_room_area_m2':max(areas.values()),
          'occupancy_kind':occ_kind,'occupancy_capacity':cap if capmap is None else None,
          'occupancy_capacity_histogram':dict(sorted((str(k),list(capmap.values()).count(k)) for k in set(capmap.values()))) if capmap else {str(cap):len(areas)},
          'occupancy_schedule_group':f"{model}:{bounds}",'arrival_departure_bounds':list(bounds),
          'lunch_zones_count':len(lunch) if lunch is not None else (len(areas) if model=='light' else 0),
          'provenance':'Generated public synthetic geometry; recorded official public 2023 weather; occupancy simulator augmentation. No private test/evaluation input and no policy outcomes used.'}
    atomic_json(plan_dir/'scenario_plan.json',plan)
    return plan

def validate_manifest(m,verify_assets=True):
    check(m.get('schema')==SCHEMA,"Unknown schema")
    check(m.get('lock_sha256')==digest({k:v for k,v in m.items() if k!='lock_sha256'}),"Manifest lock digest mismatch")
    plans=m['plans'];check(len(plans)==len({p['id'] for p in plans}),"Duplicate scenario IDs")
    folds=defaultdict(list)
    for p in plans:
        check(p['split'] in FOLDS,"Unknown split")
        if p['split']!='smoke':folds[p['split']].append(p)
        check(p['steps']>0 and p['steps']<=FOLDS[p['split']]*288,"Invalid budget")
        check(p['minimum_room_area_m2']>=20.,"Bad geometry")
        check(not any('/evaluation_scenarios/' in path or '/minneapolis' in path.lower() for path in p['input_sha256']),"Protected source used")
        if verify_assets:
            check(p['config_sha256']==sha(p['config_path']),"Gin config changed")
            for path,h in p['input_sha256'].items():check(sha(path)==h,f"Scenario asset changed: {path}")
            check(p['input_hashes']==p['input_sha256'],"Alias inconsistency")
    for f,records in folds.items():check({p['weather_group'] for p in records}<=ALLOWED_STATION[f],"Weather station leakage")
    for key in ('building_group','geometry_seed','geometry_hash','zone_map_hash','weather_group','weather_strip','occupancy_schedule_group'):
        keys={f:{p[key] for p in rs} for f,rs in folds.items()}
        for i,k in enumerate(keys):
            for j in list(keys)[i+1:]:check(keys[k].isdisjoint(keys[j]),f"{key} leakage {k}/{j}")
    for key in ('seed','occupancy_seed','convection_seed'):
        check(len({p[key] for p in plans})==len(plans),f"Reused {key}")
    check(len({p['geometry_hash'] for p in plans})==len(plans),"Geometry reused")
    if verify_assets:
        for path,h in m['generator_assets_sha256'].items():check(sha(path)==h,f"Generator asset changed: {path}")
    return True

def build(repo,out):
    data=init_repo(repo);out=out.resolve()
    check(not out.exists(),"Refuse to overwrite an existing frozen panel")
    out.mkdir(parents=True)
    source_hashes=official_assets(data)
    plans=[]
    for row in ROWS:
        plan=one_case(data,out,row);plans.append(plan)
        print(plan['id'],plan['split'],plan['weather_group'],plan['num_rooms'],plan['num_ahus'],plan['occupancy_kind'],plan['occupancy_capacity_histogram'],flush=True)
    for kind in ('occupancy','behavior'):
        # V72 acceptance prefix is a declared short experiment; V73 episodes
        # are locked full benchmark 8640-step. Nothing is run by this script.
        selected=[dict(p,steps=p['occupancy_steps'] if kind=='occupancy' else p['steps']) for p in plans]
        m={'schema':SCHEMA,'kind':kind,'repo':str(repo.resolve()),'data_root':str(data),
           'generator_assets_sha256':source_hashes,'plans':selected,
           'split_policy':'Entire generated geometry, weather station & exact strip, occupancy schedule tuple/family disjoint across train/calibration/acceptance; explicit isolated smoke excluded from folds. No data labels or reward consulted.',
           'budget_policy':'V72 occupancy validation 3-day prefixes only; V73 behavior validation 30-day 8640 steps. No model selection based on acceptance outputs.'}
        m['lock_sha256']=digest(m)
        validate_manifest(m)
        atomic_json(out/f'{kind}_manifest.json',m)
        print(kind,m['lock_sha256'],sha(out/f'{kind}_manifest.json'),flush=True)
    return out

def smoke(manifest,notebook):
    m=json.loads(manifest.read_text());validate_manifest(m)
    repo=Path(m['repo']);data=init_repo(repo)
    plan=next(p for p in m['plans'] if p['split']=='smoke')
    random.seed(plan['seed']);np.random.seed(plan['seed'])
    from Co_Kaggle.g8.rl.common import simulator as sim
    from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data
    cls=sim.load_controller(68,path=notebook)
    with sim.simulator_working_directory(data):
        env=load_hybrid_environment(Path(plan['config_path']));env.metrics_path=None
        meta=create_building_meta_data(env,Path(plan['building_metadata_dir']))
        # Exactly gateway-facing metadata/actions only: no hidden room labels.
        spec=env.action_spec();policy=cls(meta,spec);obs,_=env.reset()
        h=hashlib.sha256();rewards=[]
        for i in range(plan['steps']):
            action=sim.validate_action(policy.get_action(obs),spec)
            h.update(action['continuous_action'].tobytes()+action['discrete_action'].tobytes())
            obs,reward,done,trunc,_=env.step(action)
            check(np.isfinite(float(reward)), "Nonfinite reward in smoke")
            check(not done and not trunc,"Early simulator termination")
            rewards.append(float(reward))
        env.close()
    r={'smoke_case':plan['id'],'manifest_lock':m['lock_sha256'],'notebook_sha':sha(notebook),
       'steps':len(rewards),'finite_rewards':True,'action_hash':h.hexdigest(),
       'purpose':'API/config smoke only; no training/validation/model ranking or score claim'}
    atomic_json(manifest.parent/'smoke_receipt.json',r)
    print(json.dumps(r,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);sub=a.add_subparsers(dest='cmd',required=True)
    b=sub.add_parser('build');b.add_argument('--repo',type=Path,required=True);b.add_argument('--out',type=Path,required=True)
    v=sub.add_parser('verify');v.add_argument('--manifest',type=Path,required=True)
    s=sub.add_parser('smoke');s.add_argument('--manifest',type=Path,required=True);s.add_argument('--notebook',type=Path,required=True)
    args=a.parse_args()
    if args.cmd=='build':build(args.repo,args.out)
    elif args.cmd=='verify':
        m=json.loads(args.manifest.read_text());validate_manifest(m);print('verified',m['lock_sha256'])
    else:smoke(args.manifest,args.notebook)
