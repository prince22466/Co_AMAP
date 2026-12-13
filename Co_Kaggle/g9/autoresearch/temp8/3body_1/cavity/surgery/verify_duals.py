"""Independently verify rational lower bounds conditional on stated retained inequalities."""
import csv, json, sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from transfer import read
from choose import align
from cuts import geometry

def main(src, receipt):
    with src.open() as f:
        raw = [r for r in csv.DictReader(f) if r['n'] == '65']
    # Well-known enclosing rationals for pi, intentionally much less precise
    # than the actual source: angular error <=1e-9 in either orientation group.
    lo, hi = (F(31415926535, 10 ** 10) / 4, F(31415926536, 10 ** 10) / 4)
    for r in raw:
        a = F(r['angle'])
        assert abs(a) <= F(1, 10 ** 9) or max(abs(a - lo), abs(a - hi)) <= F(1, 10 ** 9)
    M, b, tags, terms, diamond = geometry(align(read(src, [65])[65]))
    data = json.loads(receipt.read_text())
    entries = []
    h = F(70710678118, 10 ** 11)
    assert 2 * h * h < 1
    for c, proof in zip(data['all_pair_screen'], data['all_small_duals'], strict=True):
        entries.append((set(c['A'] + c['B']), proof))
    big = next((w['selected'] for w in data['larger_patches'] if w['selected']['synergy'] > 0.02))
    for key, p in data['wide_duals'].items():
        entries.append((set(big['A'] if key == 'A' else big['B'] if key == 'B' else big['A'] + big['B']), p))
    for deleted, p in entries:
        v = [F(0)] * M.shape[1]
        rhs = F(0)
        for k, m in p['dual_components']:
            y = F(m)
            assert y >= 0 and (not deleted.intersection(tags[k]))
            r = M[k]
            for i, a in zip(r.indices, r.data):
                v[i] += y * int(a)
            n0, nh, ns = terms[k]
            rhs += y * (F(n0, 2) + nh * h - F(ns, 10 ** 9))
        assert v == [F(0)] * (len(v) - 1) + [F(1)] and rhs == F(p['certified_lower'])
    print(f"{len(entries)} rational dual witnesses checked; {len(data['all_pair_screen'])} separated small-patch pairs.")
if __name__ == '__main__':
    main(*map(Path, sys.argv[1:3]))
