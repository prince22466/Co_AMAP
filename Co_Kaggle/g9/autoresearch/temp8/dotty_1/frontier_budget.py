"""Prioritize G9 seeds by score leverage; reads public side lengths, not poses."""
from html.parser import HTMLParser
from pathlib import Path
import argparse
import json
import math
from autoresearch.common.geometry import bounds, grid_side, groups, side

class Table(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = {}
        self.n = None
    def handle_starttag(self, tag, attrs):
        at = dict(attrs)
        if tag == 'tr' and 'data-n' in at:
            self.n = int(at['data-n'])
            self.rows[self.n] = []
        if tag == 'td' and self.n is not None:
            self.rows[self.n].append(at.get('data-value'))
    def handle_endtag(self, tag):
        if tag == 'tr':
            self.n = None

def lift(base, n, L):
    """Side L plus integer L-shaped frame; allow removing tiles."""
    last = 0
    effect = {}
    for t in range(int(33-L)):
        k = math.floor(L)
        cap = min(1000,n+t*(2*k+t))
        for m in range(last+1,cap+1):
            if L+t < base[m]-1e-7:
                effect[m] = (base[m]-L-t)/math.sqrt(m)
        last = cap
    return effect

def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('baseline',type=Path)
    arg.add_argument('frontier_html',type=Path)
    p = arg.parse_args()
    ls = dict(groups(p.baseline))
    base = {n:float(grid_side(n)) for n in range(1,1001)}
    for n, rows in ls.items():
        base[n] = min(base[n],side(bounds([tuple(map(float,r)) for r in rows])))
    frontier = Table()
    frontier.feed(p.frontier_html.read_text())
    if set(frontier.rows) != set(range(1,325)) or any(len(x)!=10 for x in frontier.rows.values()):
        raise ValueError('Unexpected public table format')
    known,new = [],[]
    pruned = {n for k in range(6,32) for n in range(k*k-3,k*k+1)}|{k*k for k in range(1,32)}
    deprioritized = {k*k-4 for k in range(5,32)} | {k*k-5 for k in range(7,32)}
    for n, row in frontier.rows.items():
        # data-value columns 5 and 7 are verified upper/lower respectively.
        upper, lower = float(row[5]),max(float(row[7]),math.sqrt(n))
        if abs(upper-lower)<1e-9 and abs(base[n]-upper)<1e-7:
            pruned.add(n)
        if upper < base[n]-1e-7:
            known.append((n,upper,(base[n]-upper)/math.sqrt(n)))
        if n in ls or n in pruned or n in deprioritized or lower >= base[n]-1e-7:
            continue
        def summary(L):
            e=lift(base,n,L)
            return {'side':L,'savings':math.fsum(e.values()),'targets':len(e)}
        required = 22.077132078057012 - 22.04
        lo, hi = lower, base[n]
        if summary(lower)['savings'] > required:
            for _ in range(45):
                mid = (lo+hi)/2
                if summary(mid)['savings'] > required:
                    lo = mid
                else:
                    hi = mid
            single_seed_target = summary(lo-1e-6)
            single_seed_target['shortening'] = base[n]-single_seed_target['side']
        else:
            single_seed_target = None
        new.append({'seed':n,'published_upper':upper,'verified_lower':lower,
                    'optimistic':summary(lower), 'halfway':summary((lower+base[n])/2),
                    'single_seed_target':single_seed_target})
    print(json.dumps({'fallbacks':1000-len(ls),
                      'fallbacks_excluded':len(pruned-set(ls)),
                      'additional_fallbacks_deprioritized':len(deprioritized-pruned-set(ls)),
                      'known':sorted(known,key=lambda x:-x[2]),
                      'novel_grid_seeds':sorted(new,key=lambda x:(x['single_seed_target'] or {}).get('shortening',math.inf))[:25]},
                     indent=2))
if __name__ == '__main__':
    main()
