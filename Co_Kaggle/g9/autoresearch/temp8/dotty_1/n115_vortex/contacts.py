"""Audit whether the equal-count vortex witnesses actually rebuild near contacts."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from autoresearch.temp8.dotty_1.n115_material_transport.transport import donors,gaps,wrap
from autoresearch.temp8.dotty_1.n115_vortex.vortex import centered
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('archive',type=Path);z=a.parse_args()
    src={n:centered(q)for n,q in donors(z.baseline).items()}
    d=json.loads((z.archive/'receipt.json').read_text())
    out=[]
    for r in d['runs']:
        n=r['n']
        for u in r['arms']:
            if u['arm']!='vortex' or u['selected']!=n:continue
            p=src[n]
            with (z.archive/u['witness']['csv']).open()as f:
                q=np.array([[float(z[k])for k in ('x','y','angle')]for z in csv.DictReader(f)])
            dxy=p[:,None,:2]-q[None,:,:2]
            D=(dxy*dxy).sum(axis=2)+.18*wrap(p[:,2,None]-q[None,:,2])**2
            i,j=linear_sum_assignment(D);assert np.array_equal(i,np.arange(n))
            A,s=gaps(p);B,t=gaps(q[j]);A=set(map(tuple,A[s>-.025]));B=set(map(tuple,B[t>-.025]))
            out.append(dict(n=n,width=r['width'],trial=r['trial'],source_edges=len(A),result_edges=len(B),
                            lost=len(A-B),created=len(B-A),alternative_count=u['distinct_flowed_pose_selected'],
                            synthetic_count=u['distinct_synthetic_selected']))
    (z.archive/'contact_audit.json').write_text(json.dumps(dict(gap_threshold=.025,runs=out),indent=2)+'\n')
if __name__=='__main__':main()
