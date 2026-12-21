"""Summarize the bounded lock-first FeMoCo word experiment."""
import json
from pathlib import Path
import sys

p=Path(sys.argv[1])
by_pair=[]
for a in (65,38,48):
    rows=[json.loads(line) for line in (p/f"prelock-{a}.log").read_text().splitlines()]
    trials=[r for r in rows if r['phase']=='trial']
    by_pair.append(dict(pair=[a,a+5],direct_word_trials=len(trials),
        direct_word_pass=sum(r['direct_word_pass'] for r in trials),
        best_direct_e2_ha=min(r['metrics']['error_2'] for r in trials),
        provisional_seed_exported=rows[-1]['phase']=='prelocked'))
rows=[json.loads(line) for line in (p/'postlock-65.log').read_text().splitlines()]
b=rows[-1]
checkpoints=[r for r in rows if r['phase']=='checkpoint']
print(json.dumps(dict(direct=by_pair, postlock=dict(pair=b['pair'],checkpoints=len(checkpoints),
    passing_checkpoints=sum(r['pass_word'] for r in checkpoints),
    best_chemistry_e2_ha=min(r['metrics']['error_2'] for r in checkpoints),
    selected_by_static_score={k:b[k] for k in ('sha256','step','metrics','forward_t','static_score')},
    verified_circuit=False)),indent=2))
