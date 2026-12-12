"""Check actual pinned parser controls and finite composition gates."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from ..ultra_58_crossweave.receipt import audit
from ..ultra_318.strike import V20
from .shoulders import sources
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);args=a.parse_args();R=args.out
    C=('filtered','notches','release')
    files=[R/k/'report.json' for k in C];A,N,K=[json.loads(f.read_bytes()) for f in files]
    _,ref=sources()
    O={}
    for k,F in (('notches',N),('release',K)):
        q=F['control']['control'];O[k]=audit(R/k/q['file'],3.1)
    assert all(v['n']==9 for v in O.values())
    assert N['control']['solid_control']['area']==0.
    maybe={}
    for r in N['records']:
        d=r['source'];k=d['destination'];maybe[k]=max(maybe.get(k,0.),d['optimistic_gain'])
    z=dict(official=V20,arith_states=A['states'],breakpoints=A['models'],ordinary_gain=A['ordinary_projected_gain'],
           harvested_gain=A['trim_standalone_projected_gain'],independent_controls=O,
           areas=N['records'] and [r['upper']['area'] for r in N['records']],
           optimistic_stratified_gain=sum(maybe.values()),optimistic_stratified_distinct=len(maybe),
           paid_cases=len(K['records']),paid_two_caps_closed=sum(q['info']['zero_or_one'] for q in K['records']),
           paid_maximum_span=max(max(q['info']['necessary_span']) for q in K['records']),
           paid_witnesses=[dict(q['witness'],independent=audit(R/'release'/q['witness']['path'],
                  q['source']['width'])) for q in K['records'] if 'witness' in q],
           offers=N['offers']+K['offers'],
           sha={k:hashlib.sha256(f.read_bytes()).hexdigest() for k,f in zip(C,files)})
    (R/'audit.json').write_text(json.dumps(z,indent=2)+'\n')
    print({k:v for k,v in z.items() if k in ('arith_states','breakpoints','ordinary_gain','harvested_gain',
          'optimistic_stratified_gain','paid_cases','paid_two_caps_closed','offers')},flush=True)
if __name__=='__main__':main()
