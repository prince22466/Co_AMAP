"""Summarize measured results, failing closed when the expected validation is absent."""
import json
from pathlib import Path
import sys


def certified(checks):
    return checks is not None and set(checks) == {'decimal', 'round_trip', 'default'} and all(
        entry['reason'] == 'ok' and entry['side'] is not None for entry in checks.values())


def main(root):
    read = lambda f: json.loads((root / f).read_text())
    syn = read('controls.json')
    matched = read('matched.json')['trials']
    trans = [json.loads(x) for x in (root / 'transfer.jsonl').read_text().splitlines()]
    gate = read('gate.json')
    assert len(syn)==6 and len(trans)==20 and len(matched)==4 and len(gate['angle_bound'])==20
    assert all(certified(x['truth']) for x in syn)
    assert all(certified(x['decoy_v20']) for x in matched)
    for r, label, L in [(r,k,'box') for r in syn for k in ['joint','fixed']] + [(r,k,'box') for r in matched for k in ['repaired_by_joint','insert_only']]:
        if r[label] is not None:
            assert certified(r[label]) and all(float(v['side'])<=r[L]+1e-8 for v in r[label].values())
    all_cases=sum(r['ejections'] for r in trans)
    coarse=sum(r['surviving_ejections'] for r in gate['angle_bound'])
    fine=sum(z['survived'] for r in gate['angle_bound'] for z in r['refined'])
    assert sum(r['n_tested'] for r in gate['angle_bound'])==all_cases
    summary = {'method':'continuous two-square cavity refill',
               'reference':(root/'reference.txt').read_text().strip(),
               'synthetic':{'tests':len(syn),'joint':sum(certified(r['joint']) for r in syn),'fixed_lp':sum(certified(r['fixed']) for r in syn)},
               'matched_corruption':{'tests':len(matched),'joint':sum(certified(r['repaired_by_joint']) for r in matched),'insert_only':sum(certified(r['insert_only']) for r in matched)},
               'real':{'target_sizes':[12,20,29,39],'donor_offsets_per_size':5,'completed_cases':all_cases,'aborted':0,'offers':sum(x['proper_win'] for r in trans for x in r['certified']),'coarse_angle_envelope_survivors':coarse,'refined_angle_envelope_survivors':fine},
               'fractional_entrant_39':gate['fractional_entrant'][-1]['single_then_double']}
    s=json.dumps(summary,indent=2);(root/'summary.json').write_text(s+'\n');print(s)


if __name__=='__main__':main(Path(sys.argv[1]))
