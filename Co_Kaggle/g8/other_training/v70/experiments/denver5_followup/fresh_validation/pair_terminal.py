"""Report post-episode thermal differences; no future measurement feeds policies."""
import argparse
import json
from pathlib import Path
from statistics import mean
from compare import paired
from terminal import sha


def read_terminal(path):
    t = json.loads((path.parent / 'terminal.json').read_text())
    r = json.loads(path.read_text())
    if (t.get('receipt_sha256') != sha(path) or t['steps'] != r['steps'] or
        t['scenario'] != r['scenario'] or t['source_sha256'] != r['source_sha256'] or
        t['benchmark_sha256'] != r['bench_sha256']):
        raise ValueError('Terminal record mismatches or is unbound to its actual receipt')
    return t, r


def differences(a, b):
    for k in ('terminal_wrapper_sha256','inventory_code_sha256','benchmark_sha256','last_utc','start'):
        if a[k] != b[k]:
            raise ValueError('Unpaired terminal data: '+k)
    p,q = a['end'],b['end']
    if (p['heat_source'],p['tank_present']) != (q['heat_source'],q['tank_present']):
        raise ValueError('Plant changed')
    keys = sorted(a['last_rooms'])
    if keys != sorted(b['last_rooms']) or not keys:
        raise ValueError('Different rooms or none measured')
    delta = {}
    for k in keys:
        x=a['last_rooms'][k]; y=b['last_rooms'][k]
        if (x['occupants'],x['lower_K'],x['upper_K']) != (y['occupants'],y['lower_K'],y['upper_K']):
            raise ValueError('Incompatible final room state '+k)
        delta[k]=y['temp_K']-x['temp_K']
    ap=p['sensible_inventory_kwh_above_294K']; bp=q['sensible_inventory_kwh_above_294K']
    if (ap is None)!=(bp is None):
        raise ValueError('Different inventory types')
    stored = None if ap is None else {k:bp[k]-ap[k] for k in ('cvs','interior_mass','tank')}
    if stored is not None and any(ap[k] != bp[k] for k in ('reference_k','cvs_kwh_per_k_uniform','interior_mass_kwh_per_k_uniform','tank_kwh_per_k')):
        raise ValueError('Thermal capacities changed')
    return {
        'base_tank_end_K':p['tank_K'],'candidate_tank_end_K':q['tank_K'],
        'candidate_minus_base_stored_heat_kwh':stored,
        'tank_stored_heat_shortfall_kwh':None if not p['tank_present'] else max(0.,-stored['tank']),
        'candidate_minus_base_last_room_K':delta,
        'min_delta_room_K':min(delta.values()),'max_delta_room_K':max(delta.values()),'mean_delta_room_K':mean(delta.values()),
        'scope':'Descriptive thermal inventory, not part of the competition score. A positive stored-energy difference can have a different value in cooling and heating; terminal state alone does not establish next-opening safety.'}


def compare(base, cand):
    a, r = read_terminal(base); b,s = read_terminal(cand); paired(r,s)
    d = differences(a,b)
    # Sensitivity only, not a scored penalty: assume 1 kWh replacement fuel per kWh of unmet storage.
    if d['tank_stored_heat_shortfall_kwh'] is not None:
        d['candidate_minus_base_raw_energy_kwh_one_to_one_storage_debit'] = s['total_raw_kwh']-r['total_raw_kwh']+d['tank_stored_heat_shortfall_kwh']
    return d


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('baseline_receipt',type=Path);p.add_argument('candidate_receipt',type=Path)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(compare(a.baseline_receipt,a.candidate_receipt),indent=2,sort_keys=True,allow_nan=False)+'\n')
