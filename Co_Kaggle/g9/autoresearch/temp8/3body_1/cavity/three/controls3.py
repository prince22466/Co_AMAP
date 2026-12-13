"""A 3-needed row defect, a pairwise trap, and an independently derived mixed-bearing control."""
import json, sys
from pathlib import Path
import numpy as np
from refit import checks
from cavity import menus, joint, free_sets
from controls import mosaic, valid
from triple import solve
from certificate import check as exact_disk_check
from fractions import Fraction

def verifier(f):
    return lambda poses: checks(np.r_[f, poses])

def controls():
    L = 3.0008
    fixed = np.array([[x, y, 0.0] for y in [1.5004, 2.5006] for x in [0.50015, 1.5004, 2.50065]])
    bad = np.r_[fixed, [[0.83, 0.5001, 0.0], [2.17, 0.5001, 0.0]]]
    assert valid(checks(bad))
    angles = np.deg2rad(np.arange(0, 90, 5))
    delta = np.deg2rad(2.5)
    small = 1 / (np.sin(delta) + np.cos(delta))
    cloud = menus(bad, angles, L, pad=-1e-08, size=small)
    no_one = not any(map(len, free_sets(cloud, None)))
    pairs = []
    for i in range(len(bad)):
        m, _, _ = joint(cloud, angles, i, pad=-1e-08, sizes=(small, small))
        pairs.append({'free_index': i, 'relaxed_pair_surplus': float(m) if np.isfinite(m) else None, 'survives': m >= -1e-08})
    assert no_one and (not any((x['survives'] for x in pairs))), pairs
    decimals = [tuple((format(x, '.16g') for x in row)) for row in bad]
    exact_L = Fraction(format(L, '.16g'))
    one_exact = exact_disk_check(decimals, exact_L, 20000)
    assert one_exact['cells'] == 0
    for i, r in enumerate(pairs):
        r['disk_cell_proof'] = exact_disk_check(decimals[:i] + decimals[i + 1:], exact_L, 20000)
        assert r['disk_cell_proof']['edges'] == 0
    # Full size and only axis-aligned bearings already work when both blockers move.
    positive = solve(fixed, L, angles, verify=verifier(fixed))
    assert positive['witness_v20']
    # Deliberately too short a top strip for three; every mobile pair fits separately.
    L2 = 2.3
    wall = np.array([[0.5 + 0.0001, 0.5 + 0.0001, 0.0], [1.8 - 0.0001, 0.5 + 0.0001, 0.0]])
    trap = solve(wall, L2, np.array([0.0]), verify=verifier(wall))
    assert trap['pairwise_support_passed'] == 1 and trap['by_status'] == {'highs_infeasible_numeric': 1}, trap
    # Mixed bearing: remove a central rotated square and two corner squares. Only
    # the remaining exterior and menu reach the solver (not their hidden poses).
    p, L3 = mosaic(30, 1)
    mixed = np.delete(p, [0, 3, 4], axis=0)
    m = solve(mixed, L3, np.deg2rad([0.0, 15.0, 30.0, 45.0, 60.0, 75.0]), verify=verifier(mixed))
    assert m['witness_v20'] and any((abs(a[2]) > 0.01 for a in m['witness_poses'])), m
    return {'strictly_three_needed': {'box': L, 'initial_v20': checks(bad), 'zero_ejection_add_one_excluded': no_one, 'zero_ejection_exact_disk_cells': one_exact, 'smaller_pair_test_side': small, 'one_ejection_add_two': pairs, 'two_ejection_add_three': positive}, 'pairwise_false_positive': {'box': L2, 'result': trap}, 'hidden_mixed_bearing': {'box': L3, 'known_v20': checks(p), 'result': m}}
if __name__ == '__main__':
    rs = controls()
    Path(sys.argv[1]).write_text(json.dumps(rs, indent=2))
    print('three-needed, pairwise trap, and hidden mixed-bearing controls passed')
