"""Verify archive replay receipts and export same-state reconstructed proxy scores.

The readout did not retain original raw proxy values, AHU identity or complete
baseline trajectories. Global argmin/fallback metadata is unavailable in this
reconstruction and must never be inferred from just a pair of finite scores.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import compare
from rollout_value import read_rows, validate


def export(receipts, out, manifest):
    root = HERE.parent.parent
    rows = read_rows(root/'data/pairs.jsonl')
    validate(rows)
    opening = json.loads((root/'data/opening_audit.json').read_text())['rows']
    cases = sorted({r['case'] for r in rows})
    by_key = {}
    evidence = {}
    for case in cases:
        f = receipts/f'{case}.json'
        d = json.loads(f.read_text())
        if d['case'] != case or not d['archived_location_labels_tick_features_match'] or not d['all_replay_actions_match_pristine_v68']:
            raise ValueError(f'not a matching replay: {case}')
        expected = [(r['tick'],r['last_h']) for r in opening if r['case']==case]
        observed = [(r['tick'],r['steps']) for r in d['long_baseline_checks'] if r['matched_all_five_components']]
        if sorted(expected)!=sorted(observed):
            raise ValueError('missing preserved baseline receipt checks')
        if d['weather_exact_matches']!=8 or d['weather_candidate_reset_times_tested']!=288 or d['next_best_weather_max_error_K']<=0:
            raise ValueError('unique archived reset not verified')
        evidence[case] = dict(parent_ticks=d['parent_ticks'], scores=len(d['scores']),
          exact_features_and_labels=True, actual_start=d['actual_start'], seed=d['seed'],
          long_baseline_checks=d['long_baseline_checks'],
          sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        for s in d['scores']:
            k = (s['case'],s['tick'])
            if k in by_key:
                raise ValueError('duplicated reconstruction key')
            by_key[k] = s
    if len(by_key)!=len(rows):
        raise ValueError('incomplete archive reconstruction')
    # The historic readout omitted AHU identity. Keep re-observed AHU distinct
    # from an archived key; it is a separate reconstructed diagnostic field.
    scores=[]
    for r in rows:
        s=by_key.pop((r['case'],r['tick']))
        for field in ('case','tick','layout','weather','date','incumbent','challenger','x'):
            if r[field]!=s[field]:
                raise ValueError(f'archive field mismatch: {field}')
        scores.append(s)
    compare.join_scores(rows,scores,compare.ARCHIVE_KEY)
    report=dict(
      scope='historical diagnostic reconstruction, not recovered original cost logs; holdout reused',
      original_archive_pairs=64,
      archived_ahu_identity='missing; replay_ahu is a reconstructed observation only',
      historical_baselines='exact long-window sums checked on all four preserved examples only; raw costs and other absolute baseline receipts not retained',
      historical_global_argmin_and_reference_fallback='not captured by this replay',
      total_parent_ticks=sum(r['parent_ticks'] for r in evidence.values()),
      total_long_baseline_checks=sum(len(r['long_baseline_checks']) for r in evidence.values()),
      evidence=evidence,
      source_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
        (root/'data/pairs.jsonl',root/'data/opening_audit.json',root/'data/archive/cooling_panel.txt',
         root/'data/archive/cooling_readout.json', *sorted((HERE/'provenance').glob('*')))},
      paired_8640_step_policy='not evaluated',promotion='not accepted')
    out.write_text(''.join(json.dumps(s,allow_nan=False)+'\n' for s in scores))
    manifest.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(len(scores),'exact archive feature matches;',report['total_long_baseline_checks'],'preserved baseline sums;',report['total_parent_ticks'],'pristine parent ticks')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipts',type=Path,default=HERE/'receipts')
    p.add_argument('--out',type=Path,default=HERE/'original_scores.jsonl')
    p.add_argument('--manifest',type=Path,default=HERE/'replay_manifest.json')
    a=p.parse_args(); export(a.receipts,a.out,a.manifest)
