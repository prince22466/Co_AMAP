"""Generate globally parameterized candidate policy configurations, no room IDs or target timestamps."""
import json,random,itertools
from pathlib import Path
p=Path('sweep_config');p.mkdir(exist_ok=True)
C={}
def add(name,actor=None,v83=None):C[name]={'actor':actor or {},'v83':v83 or {}}
add('base')
for name,v in {'horizon':[4,6,8,12,16,20],'base_margin':[.005,.010,.030,.05],'sigma_mult':[.35,.65,1.25,1.6],'terminal_discount':[.6,.8,.9,1.0],'min_gain_frac':[.0002,.001,.005,.01],'max_step0_dev':[.04,.08,.20]}.items():
 for x in v:add(f'a_{name}_{x}',actor={name:x})
for name,vs in {
'r4_open_risk':[.25,.5,.75,1.5,2.0],
'r4_open_floor':[.01,.04,.30],
'r4_open_margin':[.005,.015,.025,.08],
'r4_open_soft_K':[.35,.85,1.1],
'r4_open_risk_budget':[.015,.025,.065,.09],
'r4_open_tail':[2,4,9,12],
'r4_open_risk_days':[0,2],
'r4_open_debt_tol':[.015,.12,.20],
'r4_open_gain':[.001,.01,.025],
'r4_open_pressure':[False],
'r4_open_rebound':[.2,1.0],
'r4_open_sparse':[False],
'state_scale':[.55,.8,1.2,1.5],
'positive_only':[True],
'pocc_max_close':[.04,.14,.20],
'max_relax_K_close':[.5,.9,1.75],
'recovery_weight_close':[.05,.5,1.0],
'pocc_max_core':[.035,.13],
'max_relax_K_core':[.15,.5],
'flow_gap_min':[5.,11.],
'flow_heat_max':[.2,.6],
'flow_unconfirmed_p':[.012,.05],
'flow_margin_enabled':[False],
'flow_state_weight':[.05,.25],
'pulse_blend_core':[.45,.8],
'pulse_blend_close':[.75,.98],
'pulse_blend_open':[.15,.65],
'release':[False],
'coast':[False],
}.items():
 for x in vs:add(f'v_{name}_{x}',v83={name:x})
# Epochs in gradual combinations, not target-aware parameter schedules.
rng=random.Random(61481)
for i in range(24):
 actor={'horizon':rng.choice([6,8,10,12,16]),'base_margin':rng.choice([.008,.018,.03]),'sigma_mult':rng.choice([.5,.95,1.35]),'terminal_discount':rng.choice([.75,.97,1.])}
 v83={'r4_open_risk':rng.choice([.4,.75,1.,1.4]),'r4_open_floor':rng.choice([.03,.10,.15]),'r4_open_soft_K':rng.choice([.45,.65,.85]),'r4_open_risk_budget':rng.choice([.025,.04,.075]),'r4_open_tail':rng.choice([3,6,9]),'state_scale':rng.choice([.75,1.,1.25]),'recovery_weight_close':rng.choice([.1,.2,.4]),'pocc_max_close':rng.choice([.07,.1,.13]),'max_relax_K_close':rng.choice([.8,1.25,1.6])}
 add(f'combo_{i:02d}',actor,v83)
for k,v in C.items():(p/(k+'.json')).write_text(json.dumps(v,indent=2,sort_keys=True))
# Order opening-related first, then a deterministic mix of the rest.
priority=[k for k in C if k.startswith('v_r4_open')]
rest=[k for k in C if k not in priority and k!='base'];rng.shuffle(rest)
names=['base']+priority+rest
Path('sweep_names.json').write_text(json.dumps(names,indent=2))
print('configs',len(C))
