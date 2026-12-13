"""Audit the receipt without rerunning the selector or full center refits."""
import json
import hashlib
import sys
from pathlib import Path
from collections import Counter

def audit(src,out):
    summary=json.loads((out/'summary.json').read_text())
    rows=[json.loads(line) for line in (out/'scan.jsonl').read_text().splitlines()]
    assert hashlib.sha256(src.read_bytes()).hexdigest()==summary['source_sha256']
    assert [r['n'] for r in rows]==summary['selected']
    assert len(set(summary['selected']))==len(rows)==summary['tested']==24
    for strict in (False,True):
        views=[r['stricter_repeat'] for r in rows] if strict else rows
        tag='strict_ray_status' if strict else 'ray_status'
        assert Counter(x['status'] for r in views for x in r['rays'])==summary[tag]
        for r in views:
            tested=[x['ddL'] for x in r['rays'] if x['status']=='corrected']
            assert r['best_corrected_ddL']==min(tested,default=None)
            assert all(x['min_slope']>=-max(4*r['null_tolerance'],2e-8)-1e-10
                       for x in r['rays'] if x['status']=='corrected')
            if tested:
                assert (min(tested)<-1e-5)==(r['classification']=='negative_corrected')
            else:assert r['classification']=='no_admissible_tested_ray'
        print('strict' if strict else 'nominal',summary[tag],flush=True)
    signals=[r for r in rows if r['classification'] in ('negative_corrected','negative_first_order') and r['stricter_repeat']['classification'] in ('negative_corrected','negative_first_order')]
    assert len(signals)==summary['corrected_signals']==0 and not summary['finite']
    assert not list(out.glob('offer_*.csv'))
    controls=json.loads((out/'controls.json').read_text())
    assert controls['planted_positive']['best_corrected_ddL']<-.01
    assert all(x['best_corrected_ddL']==0 for x in controls['frame_with_free_rattler'])
    print('No finite real refit triggered. Rotational control and free rattler are distinct.',flush=True)
if __name__=='__main__':audit(*map(Path,sys.argv[1:3]))
