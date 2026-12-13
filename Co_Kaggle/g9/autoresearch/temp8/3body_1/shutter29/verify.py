"""Audit the sealed rejected pilot without calling a nonlinear optimizer."""
from pathlib import Path
import csv, io, json, math, sys, hashlib
import pandas as pd
import chamber as C
from autoresearch.common.metric_v20 import evaluate_single_puzzle

def digest(raw):
    return hashlib.sha256(raw.encode()).hexdigest()

def poses(row):
    x=row['final']
    C.need(len(x)==24 and all(map(math.isfinite,x)),'numeric output')
    p=[(*x[i:i+3],1.) for i in range(0,24,3)]
    C.need(all(0<=a<=C.X and 0<=b<=C.Y and abs(t)<=math.pi for a,b,t,_ in p),'domains')
    return p

def rank(row):
    return row['max_error'],row['squared'],row['idx']

def parser_checks(p):
    # Diagnostic only. No rejected candidate written as a score file.
    raw='square_id,x,y,angle\n'+''.join(
        f'{i},{x:.17g},{y:.17g},{t:.17g}\n' for i,(x,y,t,_) in enumerate(p))
    out={'digest':digest(raw)}
    for route in ['literal','round_trip','default']:
        src=raw if route=='literal' else pd.read_csv(io.StringIO(raw),
               float_precision='round_trip' if route=='round_trip' else None).to_csv(index=False)
        rows=list(csv.DictReader(io.StringIO(src)))
        C.need([int(q['square_id']) for q in rows]==list(range(29)),'count and ids')
        z=[(float(q['x']),float(q['y']),float(q['angle']),1.) for q in rows]
        r=C.audit(z,'padded')
        _,_,side,why=evaluate_single_puzzle(29,rows)
        C.need(r['minimum_pair']<-.01 and side is None and why!='ok','negative check')
        out[route]={'side':side,'v20':why,'physical':r}
    return out

def pilot(key,root):
    text=(root/(key+'.json')).read_text()
    d=json.loads(text)
    normal,repair=d['ordinary'],d['repairs']
    C.need(d['complete'] and d['arm']==key and len(normal)==64 and len(repair)==8,'cohort')
    C.need([q['idx'] for q in normal]==list(range(64)),'starts')
    C.need([q['idx'] for q in repair]==[q['idx'] for q in sorted(normal,key=rank)[:8]],'ranks')
    C.need(all(0<q['calls']<=600 for q in normal) and all(0<q['calls']<=200 for q in repair),'budget')
    summary={'outcomes_digest':digest(text)}
    for label,rows in [('LBFGSB',normal),('SLSQP',repair)]:
        role=0; events=[]
        for r in rows:
            p=poses(r)
            m=C.audit(p,'chamber')['min_margin']
            C.need(m < -.01 and abs((3e-8-m)-r['max_error'])<2e-12,'independent maximum error')
            if key=='A':
                b=C.breach(p)
                C.need(max(z['signed_horizontal_breach'] for z in b)>=(1-C.DELTA+2*min(m,0))/3-C.TOL,
                       'row retraction allowing endpoint wall overruns')
                moved=[]
                for z in b:
                    left=C.corners(p[z['i']])
                    right=C.corners(p[z['j']])
                    reverse=max(v.real for v in right)-min(v.real for v in left)
                    if (z['true_SAT']>=-C.TOL and reverse>0 and
                            z['signed_horizontal_breach']>=(1-C.DELTA)/3-C.TOL):
                        moved.append(dict(**z,reverse_breach=reverse))
                if moved:
                    role+=1
                    events.append(dict(idx=r['idx'],pairs=moved))
        summary[label]=dict(trials=len(rows),calls=sum(r['calls'] for r in rows),
               cap_hits=sum(r['status']=='cap' for r in rows),
               best_error=min(r['max_error'] for r in rows),legal_chambers=0)
        if key=='A':
            summary[label]['at_least_one_retracted_pair_legal']=role
            summary[label]['retractions']=events
    best=min(normal+repair,key=rank)
    p=poses(best)
    if key=='A': summary['best_row']=C.breach(p)
    summary.update(best_index=best['idx'],stage='SLSQP' if best in repair else 'LBFGSB',
                   chamber=C.audit(p,'chamber'),transport=parser_checks(C.pad(C.assemble(p))))
    return summary

if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    controls=C.controls()
    C.need(controls==json.loads((root/'controls.json').read_text()),'controls')
    data={a:pilot(a,root) for a in ('A','B')}
    print(json.dumps(data,indent=2,sort_keys=True))
