"""Continuous forward projection of fixed positive spectral channels; FeMoCo only."""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from quantized_pursuit import read_target
from spectral_frames import density_spectrum, optimize_clusters
from unlock_sixth import sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    t,pair,edges=read_target(a.source)
    r,c=20,15
    vals,mats,dens,tail=density_spectrum(t,r,c,pair)
    settings=[('bands',np.arange(r*c).reshape(r,c)),('affinity',optimize_clusters(dens,(r,c),vals))]
    out=dict(baseline_sha256=sha(a.source),unstructured_positive_rank=r*c,unstructured_tail_ha=tail,results={})
    for nm,labels in settings:
        rows=[]
        for p in (7,10,14,20,31):
            x=[]; retain=[]
            for sel in labels:
                weights=vals[sel] ** 0.65
                d=(weights @ dens[sel]).reshape(pair.n,pair.n)
                _,v=eigh(d,check_finite=False)
                v=v[:,-p:]
                m=v.T@mats[sel]@v
                retain.extend(np.sum(m*m,axis=(1,2)).tolist())
                vmp=v@m@v.T
                packed=vmp[:,pair.i,pair.j]*pair.d
                x.append(np.sqrt(vals[sel,None])*packed)
            x=np.concatenate(x)
            weighted=np.dot(vals[labels.ravel()]**2,retain)/np.square(vals).sum()
            error=float(np.linalg.norm(t-x.T@x))
            rows.append(dict(common_physical_dimension=p,full_symmetric_frame_rows=p*(p+1)//2,
                             lambda_squared_weighted_channel_mass_retained=float(weighted),
                             projected_spectral_witness_E2_ha=error))
            print(nm,rows[-1],flush=True)
        out['results'][nm]=rows
        a.out.write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__': main()
