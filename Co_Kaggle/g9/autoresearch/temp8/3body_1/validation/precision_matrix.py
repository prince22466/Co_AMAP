"""Stress-test decimal rounding and center clearance on pinned v20."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from decimal import Decimal as D, localcontext
import hashlib
from itertools import product
import json
from pathlib import Path
from autoresearch.common.metric_v20 import evaluate_single_puzzle

SIZES=(11,28,106,155,182,210,232,241,307,342,371,421,696,801)
DIGITS=(8,10,12,16)
SCALES=('0','1e-10','1e-9','1e-8','1e-7','1e-6')

def inputs(path):
    out={n:[] for n in SIZES}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            n=int(row['n'])
            if n in out:
                out[n].append(row)
    assert all(n==len(r) for n,r in out.items())
    return out

def rounded(rows,places,gap):
    with localcontext() as c:
        c.prec=64
        gap=D(gap)
        quantum=D(1).scaleb(-places)
        x,y,a=zip(*((D(row['x']),D(row['y']),D(row['angle'])) for row in rows))
        u,v=sum(x)/len(x),sum(y)/len(y)
        s=1+gap
        # Always center first: no chance result depends on gross translation.
        return [dict(square_id=str(i),
                     x=str(((xx-u)*s).quantize(quantum)),
                     y=str(((yy-v)*s).quantize(quantum)),angle=str(aa.quantize(quantum)))
                for i,(xx,yy,aa) in enumerate(zip(x,y,a))]

def score(n,rows):
    _,value,side,reason=evaluate_single_puzzle(n,rows)
    return dict(ok=side is not None,side=str(side) if side is not None else None,
                score=float(value),reason=reason)

def work(job):
    n,rows=job
    baseline=score(n,rows)
    assert baseline['ok']
    runs={}
    for places,gap in product(DIGITS,SCALES):
        f=score(n,rounded(rows,places,gap))
        f['score_delta']=f['score']-baseline['score'] if f['ok'] else None
        runs[f'{places}/{gap}']=f
    return n,dict(baseline=baseline,runs=runs)

def summarize(doc):
    for k,t in doc['table'].items():
        t['sum_delta']=sum(r['runs'][k]['score_delta'] or 0
                           for r in doc['groups'].values()) if t['accepted'] else None
    doc['min_tested_clearance']={
        n:{str(d):next((g for g in SCALES if r['runs'][f'{d}/{g}']['ok']),None)
           for d in DIGITS} for n,r in doc.pop('groups').items()}
    return doc

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--detailed',action='store_true')
    p=parser.parse_args()
    base=inputs(p.input)
    digest=hashlib.sha256(p.input.read_bytes()).hexdigest()
    assert digest=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
    bad=[dict(x='0',y='0',angle='0',square_id=str(i)) for i in range(2)]
    assert all(not score(2,rounded(bad,d,g))['ok'] for d,g in product(DIGITS,SCALES))
    with ProcessPoolExecutor(2) as pool:
        out=dict(pool.map(work,base.items()))
    table={}
    for d,g in product(DIGITS,SCALES):
        r=[k['runs'][f'{d}/{g}'] for k in out.values()]
        table[f'{d}/{g}']=dict(accepted=sum(x['ok'] for x in r),
                               max_delta=max((x['score_delta'] for x in r if x['ok']),default=None))
    doc=dict(baseline_sha256=digest,tested=SIZES,negative_control_rejected=True,
             table=table,groups=out)
    p.out.write_text(json.dumps(doc if p.detailed else summarize(doc),indent=2)+'\n')

if __name__=='__main__':
    main()
