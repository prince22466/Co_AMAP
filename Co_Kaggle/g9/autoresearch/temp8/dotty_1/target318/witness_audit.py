"""Four-route saved-byte validation of the n318 seam growth diagnostic witnesses."""
import argparse,csv,hashlib,io,json
from pathlib import Path
import pandas as pd
from autoresearch.common.score_official import verify
def rows(s):
    return [tuple(x[k] for k in ('x','y','angle')) for x in csv.DictReader(io.StringIO(s))]
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('out',type=Path);a=q.parse_args()
    D=a.out
    audit=dict(receipt_sha256=hashlib.sha256((D/'receipt.json').read_bytes()).hexdigest(),
               routes=['decimal','python_float_repr','pandas_round_trip','pandas_default'],csv={})
    for src in sorted(D.glob('*.csv')):
        b=src.read_bytes();s=b.decode('utf-8')
        raw=rows(s);n=len(raw)
        routes={'decimal':raw,'python_float_repr':[tuple(repr(float(v)) for v in x)for x in raw]}
        for mode,prec in [('pandas_round_trip','round_trip'),('pandas_default',None)]:
            routes[mode]=rows(pd.read_csv(io.StringIO(s),float_precision=prec).to_csv(index=False))
        cert={}
        for mode,q in routes.items():
            n,v,t,why=verify((n,q))
            assert t is not None
            cert[mode]=dict(side=t,score=v,reason=why)
        audit['csv'][src.name]=dict(n=n,sha256=hashlib.sha256(b).hexdigest(),verdict=cert)
    (D/'four_route_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
if __name__=='__main__':main()
