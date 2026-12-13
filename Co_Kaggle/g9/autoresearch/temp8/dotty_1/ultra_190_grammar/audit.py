"""Replay saved n190 stress panels without solving for centers."""
import argparse,io,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify
from ..ultra_318.strike import intra,verts
from .grammar import row_data,angular_discount,N,K

def witness(path,L):
    [(n,d)]=list(groups(path));m={'decimal':d,'python':[[repr(float(x)) for x in r] for r in d]}
    for label,mode in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        t=pd.read_csv(path,float_precision=mode).to_csv(index=False);D=pd.read_csv(io.StringIO(t),dtype=str)
        m[label]=list(map(tuple,D[['x','y','angle']].to_numpy()))
    rr={}
    for k,raw in m.items():
        P=np.asarray(raw,float);v=verts(P).reshape(-1,2);r=verify((n,raw))
        assert np.min(v)>=-1e-10 and np.max(v)<=L+1e-10 and intra(P)>=2e-8 and r[2] is not None
        rr[k]=float(r[2])
    return rr

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('panels',type=Path);a.add_argument('relax',type=Path);a.add_argument('out',type=Path);args=a.parse_args()
    arcs=json.loads(args.panels.read_text())
    rel=json.loads((args.relax/'report.json').read_text())
    records=[]
    for row in arcs:
        r=row['meta'];d=row['band'];g=row_data(r,row['L'])
        hi=d['lo'];cap=-math.inf;err=0.
        assert not d['unresolved']
        assert angular_discount(g.q,hi)<N-(K-1)*row['L']+1e-12
        for p in sorted(d['closed'],key=lambda x:x['lo']):
            assert abs(hi-p['lo'])<1e-14
            hi=p['hi'];w=np.zeros(g.n+4*N)
            assert all(x>=0. for x in p['weight'])
            w[p['owners']]=p['weight']
            z=g.panel(p['lo'],hi,w)
            assert z<0. and abs(z-p['upper'])<2e-13
            cap=max(cap,z)
            m=.5*(p['lo']+hi)
            A,b,Ap,bp=g.coeff(m)
            plus,bplus,*_=g.coeff(m+1e-6);minus,bminus,*_=g.coeff(m-1e-6)
            aerr=np.max(abs(((plus-minus)/(2e-6)-Ap).data)) if Ap.nnz else 0.
            berr=np.max(abs((bplus-bminus)/(2e-6)-bp))
            err=max(err,aerr,berr)
        assert abs(hi-d['hi'])<1e-14 and err<1e-8
        records.append(dict(pattern=r['pattern'],field=r['field'],owner=r['owner'],panels=len(d['closed']),
                            covered=[d['lo'],hi],largest_scalar_upper=cap,
                            max_independent_derivative_error=err))
        print(records[-1],flush=True)
    lower={k:witness(args.relax/v['file'],float(k) if k!='14.0' else 13.99995) for k,v in rel['best_actual'].items()}
    args.out.write_text(json.dumps(dict(arcs=records,lower=lower),indent=2)+'\n')
if __name__=='__main__':main()
