"""Upper bounds for every rounded winding bank after small free per-square moves."""
import argparse, csv, hashlib, io, json, math, subprocess, tempfile
from pathlib import Path
import numpy as np
from autoresearch.temp8.dotty_1.n190_winding.winding import W,GUARD
def audit(s):
    it=iter(s.splitlines());out=[]
    for L0 in W:
        for d0,e0 in ((.025,.02),(.06,.06),(.1,.08)):
            li=next(it).split();L,d,e,sigma=map(float,li[:4]);top,idx,n=map(int,li[4:])
            assert (L,d,e)==(L0,d0,e0)
            assert abs(sigma-(1-2*math.sqrt(2)*d)/(math.cos(e)+math.sin(e)))<1e-14
            hist={int(k):int(v)for k,v in (p.split(':')for p in next(it).split())}
            assert sum(hist.values())==1600 and max(hist)==top
            q=np.array([list(map(float,next(it).split()))for _ in range(n)])
            labels=q[:,3].astype(int)
            assert np.array_equal(np.unique(labels),np.arange(top))
            tight=9.
            for k in range(top):
                ind=np.flatnonzero(labels==k)
                y,z=np.triu_indices(len(ind),1)
                a,b=q[ind[y]],q[ind[z]]
                a0,b0=a[:,2],b[:,2]
                dxy=b[:,:2]-a[:,:2]
                f=lambda t:np.maximum(abs(np.cos(t)*dxy[:,0]+np.sin(t)*dxy[:,1]),
                                      abs(np.cos(t)*dxy[:,1]-np.sin(t)*dxy[:,0]))
                overlap=.5*sigma*(1+abs(np.sin(a0-b0))+abs(np.cos(a0-b0)))-np.maximum(f(a0),f(b0))
                tight=min(tight,float(np.min(overlap,initial=9.)))
                assert np.all(overlap>GUARD), (L,d,k)
            out.append(dict(W=L,center_component_move=d,max_rotation_rad=e,inscribed_side=sigma,all_bank_upper=top,
                            upper_histogram=hist,representative_trial=idx,representative_bank=n,proof_min_margin=tight))
    assert next(it,None) is None
    return dict(raw_sha256=hashlib.sha256(s.encode()).hexdigest(),runs=out)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);z=a.parse_args();z.out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as b:
        B=Path(b)
        subprocess.run(['g++','-O3','-march=native','-fopenmp',str(Path(__file__).with_suffix('.cpp')),'-o',str(B/'robust')],check=True)
        subprocess.run([str(B/'robust'),str(B/'raw')],check=True)
        raw=(B/'raw').read_text()
    d=audit(raw);(z.out/'receipt.json').write_text(json.dumps(d,indent=2)+'\n')
    print([(a['W'],a['center_component_move'],a['all_bank_upper'])for a in d['runs']])
if __name__=='__main__':main()
