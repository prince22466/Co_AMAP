"""One fixed-budget diagnostic. No physical target rows read or exported."""
import resource
resource.setrlimit(resource.RLIMIT_CPU, (150, 150))
import json
from itertools import combinations
from pathlib import Path
import sys
import time
import numpy as np
from closure import Pair, mask
from material import control, parents, source, ensure, hard, BOUND, certify


def fixture():
    a,b = control()
    all_sites = np.ones(16, bool)
    p = Pair(a,b,all_sites,all_sites)
    ensure(p.size==16, 'fixture matching')
    straight = p.straight()
    cross, count, stop = p.crossed(10000000)
    ensure(straight and cross and not stop, 'control arm')
    hard(p.choose(straight[0]), 5.449490)
    hard(p.choose(cross[0]), 5.449490)
    # Choose the four compact rooms. Opposite diagonal A rooms and the
    # complementary B pair have crossing chords between their innermost sites.
    U = mask(np.flatnonzero(a[:,2]==0))
    compact = p.choose(U)
    ensure((compact[:,2]==0).all(), 'checkerboard')
    return dict(a=hard(a,5.449490),b=hard(b,5.449490),straight=straight[1],
                crossing=cross[1],tests=count,compact=certify(compact, 5.000001))


def process(path):
    info = dict(registration='4925a9cab625a2897c65fb0a4d09a29b444001ab',fixture=fixture())
    print('control accepted',flush=True)
    if path=='fixture':
        return info
    a,core,end,info['source'] = source(path)
    fam = list(parents(a))
    ensure(len(fam)==32,'mounts')
    info['parents'] = [hard(q, BOUND) for q in fam]
    print('all parents accepted',info['source'],flush=True)
    records, first = [], {}
    tests = 0
    for i,j in combinations(range(len(fam)),2):
        p = Pair(fam[i], fam[j], core, end)
        record = dict(pair=[i,j],edges=len(p.i),matching=p.size)
        if p.size<444:
            first['maximum_union'] = certify(p.maximum_union(),BOUND)
            record['stop'] = 'imperfect'
            records.append(record)
            break
        record.update(scc=len(set(p.lab)),largest=int(np.max(np.bincount(p.lab))),
                      core_scc=[len(set(p.lab[p.ua])),len(set(p.lab[p.ub[p.m]]))],
                      unique=[int(p.ua.sum()),int(p.ub.sum())],
                      endpoints=[int(p.ea.sum()),int(p.eb.sum())])
        straight = p.straight()
        cross, used, capped = p.crossed(10000000-tests)
        tests += used
        record.update(tests=used,capped=capped)
        for key,pick in [('straight',straight),('crossed',cross)]:
            if pick is not None:
                U, tag = pick
                z = p.choose(U)
                record[key] = dict(A=hex(U),detail=tag)
                if key not in first:
                    first[key]=dict(pair=[i,j], replay=certify(z, BOUND))
        records.append(record)
        if len(records)%100==0:
            print(len(records),'pairs;',tests,'tests;',list(first),round(time.process_time(),2),flush=True)
    info.update(summary=dict(pairs=len(records), perfect=sum(r['matching']==444 for r in records),
                 straight=sum('straight' in r for r in records), crossed=sum('crossed' in r for r in records),
                 treatment_capped=sum(r.get('capped',False) for r in records),tests=tests),
                first=first,records=records)
    print(info['summary'],flush=True)
    return info


if __name__=='__main__':
    out = process(sys.argv[1])
    Path(sys.argv[2]).write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print('process CPU seconds:',time.process_time())
