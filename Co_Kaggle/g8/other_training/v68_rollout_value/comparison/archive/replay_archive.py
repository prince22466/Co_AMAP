"""Reconstruct historical _rollout_score() values from unaltered incumbent replay.

The archive lost raw proxy costs and full baseline receipts. Match 64 sampled
keys, candidate labels, and seven features against immutable archived labels;
compare four preserved long-window baseline receipts when available. Not a
recovery of the original raw logs or verification of all challenger trajectories.
"""
import argparse
import csv
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / 'collector'))
import collect


def start_from_weather(repo, scenario, rows):
    layout, strip = scenario.split('/')
    data = repo / 'Co_Kaggle/g8/competition_material/Data/smart_buildings'
    city = strip.rsplit('_', 1)[0]
    path = data / 'weather/csv' / f'{city}.csv'
    with path.open() as f:
        temps = {datetime.strptime(r['Time'], '%Y%m%d-%H%M'): float(r['TempC']) + 273.15
                 for r in csv.DictReader(f)}
    day = datetime.strptime(rows[0]['date'], '%Y-%m-%d')
    def temp(t):
        start = t.replace(minute=0)
        nxt = start + timedelta(hours=1)
        return float(np.float32(temps[start] + (temps[nxt] - temps[start])*t.minute/60))
    # The gateway exposes float32 outside temperatures. Search all 5m start
    # times, not by inspecting reward/comfort labels or adjusting the seed.
    candidates = []
    for minutes in range(0, 1440, 5):
        start = day + timedelta(minutes=minutes)
        err = max(abs(temp(start + timedelta(minutes=5*r['tick'])) -
                      (290 + 10*r['x'][0])) for r in rows)
        candidates.append((err, start))
    ranked = sorted(candidates)
    collect.check(ranked[0][0] == 0 and ranked[1][0] > 0, 'reset not uniquely recovered from weather')
    return ranked[0][1].strftime('%Y-%m-%d %H:%M'), ranked[1][0]


def historical_alt(d, ordinal):
    """The archived cooling_screen.py rule (NOT the prospective pure-cooling filter)."""
    inc = int(d['best_idx'])
    def action_bytes(i):
        return b''.join(np.asarray(d[k][i]).tobytes() for k in
                        ('run0','sat0','recirc0','peak0','dampers','valve0'))
    if np.min(d['demand']) >= -.02 or d['forecast_risk']:
        return None
    eligible = [int(i) for i in np.flatnonzero(np.isfinite(d['costs']))
                if i != inc and action_bytes(i) != action_bytes(inc)
                and d['labels'][i].startswith('sat_')
                and abs(d['sat0'][i] - d['sat0'][inc]) > 1e-6]
    below = [i for i in eligible if d['sat0'][i] < d['sat0'][inc]]
    above = [i for i in eligible if d['sat0'][i] > d['sat0'][inc]]
    options = (below or above) if ordinal % 2 == 0 else (above or below)
    return min(options, key=lambda i: (abs(d['sat0'][i] - d['sat0'][inc]), d['costs'][i], i)) if options else None


class Capture:
    def __init__(self, rows):
        self.rows = rows
        self.scores = []
        self.tick = -1
        self.last = -1000

    def hook(self, d):
        inc = int(d['best_idx'])
        if self.tick < 4 or self.tick - self.last < 8 or len(self.scores) >= len(self.rows):
            return inc
        i = len(self.scores)
        alt = historical_alt(d, i)
        if alt is None:
            return inc
        r = self.rows[i]
        x = collect.features(d, inc, alt)
        collect.check(self.tick == r['tick'], f'{r["case"]}: archive tick differs; expected {r["tick"]}, got {self.tick}')
        collect.check((d['labels'][inc],d['labels'][alt]) == (r['incumbent'],r['challenger']), 'archive candidate labels differ')
        collect.check(bool(np.max(d['demand']) <= .02) == (r['load'] == 'cool-only'), 'archive load type differs')
        collect.check(x == r['x'], f'archive features differ at tick {self.tick}: {np.asarray(x)-r["x"]}')
        cost = d['costs']
        collect.check(np.isfinite(cost[[inc,alt]]).all(), 'nonfinite reconstructed costs')
        self.scores.append(dict(case=r['case'], tick=r['tick'], layout=r['layout'], weather=r['weather'],
              date=r['date'], incumbent=r['incumbent'], challenger=r['challenger'], x=x,
              replay_ahu=int(d['self']._cur_ahu_idx), incumbent_index=inc, challenger_index=alt,
              score_incumbent=float(cost[inc]), score_challenger=float(cost[alt]),
              score_challenger_minus_incumbent=float(cost[alt]-cost[inc]),
              score_reference_p10=float(cost[0]) if np.isfinite(cost[0]) else None,
              horizon_ticks=int(d['self'].horizon), min_gain_frac=float(d['self'].min_gain_frac)))
        self.last = self.tick
        return inc


def replay(args):
    from Co_Kaggle.g8.rl.common import simulator as sim
    repo = args.repo
    source = HERE.parent.parent / 'data'
    rows = [r for l in (source/'pairs.jsonl').read_text().splitlines() if (r:=json.loads(l))['case']==args.case]
    collect.check(len(rows)==8, 'expected eight archived decisions')
    scenario = rows[0]['layout'] + '/' + rows[0]['weather']
    initial_time, runner_up_gap = start_from_weather(repo, scenario, rows)
    audits = [r for r in json.loads((source/'opening_audit.json').read_text())['rows'] if r['case']==args.case]
    last_tick = max([rows[-1]['tick'] + 48] + [r['tick']+r['last_h'] for r in audits])
    root = sim.default_data_root()
    sys.path.insert(0, str(root))
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    nb = repo / 'Co_Kaggle/g8/submissions' / collect.NOTEBOOK
    capture = Capture(rows)
    seed = 184271
    random.seed(seed)
    np.random.seed(seed)
    trace = []
    with tempfile.TemporaryDirectory() as t:
        work = Path(t)
        instrumented, original = collect.make_policies(nb, work, sim.load_controller)
        cfg = root/'smart_buildings/training_scenarios'/scenario/'config.gin'
        cfgcopy = work/'case.gin'
        cfgcopy.write_text(collect.make_config(cfg, initial_time, seed))
        with sim.simulator_working_directory(root):
            env = load_hybrid_environment(cfgcopy)
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.
            spec = env.action_spec()
            meta = create_building_meta_data(env, cfg.parent)
            model, baseline = instrumented(meta, spec), original(meta, spec)
            model.actor._value_probe = capture.hook
            obs, _ = env.reset()
            actual_start = env.building.current_timestamp.isoformat()
            collect.check(env.building.current_timestamp.strftime('%Y-%m-%d %H:%M') == initial_time, 'actual reset mismatch')
            for tick in range(last_tick):
                capture.tick = tick
                act = sim.validate_action(model.get_action(obs), spec)
                collect.check(collect.digest(act)==collect.digest(sim.validate_action(baseline.get_action(obs),spec)),
                              'instrumentation perturbed pristine V68')
                obs, rew, done, truncated,_=env.step(act)
                collect.check(not(done or truncated), 'unexpected termination')
                # Historical protocol re-read reward info (prospective protocol
                # instead captures the native call). Reproduce it here exactly.
                info,response=env.get_reward_info_and_response()
                parts=sim.weighted_losses(response.normalized_productivity_regret,
                                      response.normalized_energy_cost, response.normalized_carbon_emission,
                                      env.reward_function.weights)
                collect.check(np.isclose(-float(rew),sum(parts.values()),rtol=1e-7,atol=1e-8), 'reward mismatch')
                cold=hot=0
                for name,room in sorted(info.zone_reward_infos.items()):
                    if room.average_occupancy>0:
                        cold+=room.zone_air_temperature<room.heating_setpoint_temperature
                        hot+=room.zone_air_temperature>room.cooling_setpoint_temperature
                trace.append([parts[k] for k in ('energy','carbon','comfort')]+[cold,hot])
            env.close()
        long_checks=[]
        for r in audits:
            val=np.sum(trace[r['tick']:r['tick']+r['last_h']],axis=0).tolist()
            collect.check(val == r['last_baseline'], f'long baseline mismatch {r["tick"]}: {np.asarray(val)-r["last_baseline"]}')
            long_checks.append(dict(tick=r['tick'],steps=r['last_h'],matched_all_five_components=True))
        collect.check(len(capture.scores)==len(rows),'not all archived keys replayed')
        receipt=dict(case=args.case, scenario=scenario, actual_start=actual_start, seed=seed, weather_exact_matches=8,
                     weather_candidate_reset_times_tested=288, next_best_weather_max_error_K=runner_up_gap,
                     archived_location_labels_tick_features_match=True, replay_ahu_not_archived=True,
                     all_replay_actions_match_pristine_v68=True, parent_ticks=last_tick, long_baseline_checks=long_checks,
                     notebook_sha256=collect.V68_SHA256, config_sha256=hashlib.sha256(cfgcopy.read_bytes()).hexdigest(),
                     scores=capture.scores)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(args.case, 'matched scores',len(capture.scores),'long baselines',len(long_checks),'ticks',last_tick,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',required=True,type=Path)
    p.add_argument('--case',required=True)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();a.repo=a.repo.resolve()
    sys.path.insert(0,str(a.repo)); replay(a)
