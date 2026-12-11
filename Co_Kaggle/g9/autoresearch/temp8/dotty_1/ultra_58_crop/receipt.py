"""Cross-check rigid overlap depths without the C++ rectangle sweep."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from .crop import PAD,prep,rotate,reconstruct
from ..ultra_58_crossweave.receipt import audit
from ..ultra_318.strike import verts,hv

def independent(P,L):
    h=hv(P);x,y=P[:,:2].T
    X=x+h-L+PAD;U=x-h-PAD
    Y=y+h-L+PAD;V=y-h-PAD
    best=0
    for a in np.unique(X):
        ok=(X<=a+2e-11)&(U>=a-2e-11)
        if int(ok.sum())<=best:continue
        y=np.sort(Y[ok]);v=np.sort(V[ok])
        depth=np.searchsorted(y,y+2e-11,side='right')-np.searchsorted(v,y-2e-11,side='left')
        best=max(best,int(depth.max()))
    return best

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('run',type=Path);args=a.parse_args();R=args.run
    files=('report.json','refine.json','overlay.json','plateau.json')
    P,U,T,C=[json.loads((R/f).read_bytes()) for f in files]
    D=prep(R,1000);rows=[]
    assert U['tested']==U['closed']==207 and not U['still_unresolved']
    for i,r in enumerate(P['records']):
        L=r['width'];Lovers=T[i];match=C[i]
        assert L==Lovers['width']==match['width']
        assert r['closed']+(U['closed'] if i==0 else 0)==r['donors']==538
        n=r['n_best'];assert n<=55 and len(Lovers['records'])==18
        assert Lovers['upper']==Lovers['actual']==n
        assert max(s['upper'] for s in match['records'])==match['best']==n
        assert max(max(k for p in s['translation_halfspan'] for k in p) for s in Lovers['records'])>.01
        assert independent(D[-52],L)==r['control_zero']==41
        for z in r['ranked'][:10]:
            Q=D[z[0]]
            assert independent(Q,L)==z[3] and independent(rotate(Q,z[7]),L)==z[4]
        w=r['best'];c=r['control'];best=audit(R/w['file'],L);control=audit(R/c['file'],L)
        assert abs(best['side']-w['side'])<1e-12 and abs(control['side']-c['side'])<1e-12
        rows.append(dict(width=L,donors=r['donors'],matched_zero_max=r['max_zero'],observed_max=n,
                 covered_against_56=r['donors'],total_interval_nodes=r['branches']+(U['branches'] if not i else 0),
                 reentered_best=Lovers['actual'],alternate_tested=match['unique_selected'],
                 crop_bound=55,best=best,planted_control_zero=r['control_zero'],control=control))
    z=dict(ledger_sha={f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in files},records=rows)
    (R/'receipt.json').write_text(json.dumps(z,indent=2)+'\n')

if __name__=='__main__':main()
