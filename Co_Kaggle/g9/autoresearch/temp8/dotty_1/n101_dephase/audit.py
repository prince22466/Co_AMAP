"""Audit collapsed nonrigid n101 modes from saved physical witness bytes."""
from argparse import ArgumentParser
import hashlib,json,math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups,bounds
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,wrap
from autoresearch.temp8.dotty_1.n92_collective.collective import center,contact
from .modes import BASE,TRACK,N

def summary(base,arr,labels):
    A=center(base);B=center(arr);drop=abs(wrap(B[:,2]-A[:,2]));W=labels[0];X=labels[1]
    near=[set(),set()]
    cores=set(W);out=set(X)
    for k,P in enumerate((A,B)):near[k]=contact(P,TRACK)
    def tag(v):
        a,b=v
        return ('core_core'if a in cores and b in cores else
                'core_interface'if (a in cores and b in out)or (b in cores and a in out)else 'elsewhere')
    C0,C1=near
    return dict(max_core_angle_drift_deg=float(np.rad2deg(max(drop[W]))),
                max_outer_angle_drift_deg=float(np.rad2deg(max(drop[X]))),
                max_core_center_drift=float(np.linalg.norm((A-B)[W,:2],axis=1).max()),
                core_near_contacts_count_original=len([v for v in C0 if tag(v)=='core_core']),
                core_near_contacts_lost=len([v for v in C0-C1 if tag(v)=='core_core']),
                core_near_contacts_added=len([v for v in C1-C0 if tag(v)=='core_core']),
                cross_interface_lost=len([v for v in C0-C1 if tag(v)=='core_interface']),
                cross_interface_added=len([v for v in C1-C0 if tag(v)=='core_interface']),
                core_axis_bbox_widths=list(np.subtract(bounds(B[W])[2:],bounds(B[W])[:2])))
def main():
    a=ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("run",type=Path);z=a.parse_args()
    assert hashlib.sha256(z.baseline.read_bytes()).hexdigest()==BASE
    raw=next(x for n,x in groups(z.baseline)if n==N);P=np.array(raw,float)
    R=json.loads((z.run/'receipt.json').read_text())
    spec=R['spec'];D=[spec['core_labels'],spec['outward_direct_labels']]
    witness={}
    for f in sorted(z.run.glob('*.csv')):
        [(n,rows)]=list(groups(f));assert n==101
        W=routes(n,rows);assert all(t['side']for t in W.values())
        r=summary(P,np.asarray(rows,float),D)
        r['side']=max(float(t['side'])for t in W.values());r['sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
        witness[f.name]=r
    v=dict(reference_source=BASE,near_contact_threshold=TRACK,number_exact_witnesses=len(witness),
           data=witness,overall=dict(
             max_core_angle_moved_deg=max(q['max_core_angle_drift_deg']for q in witness.values()),
             max_outward_angle_moved_deg=max(q['max_outer_angle_drift_deg']for q in witness.values()),
             max_core_center_moved=max(q['max_core_center_drift']for q in witness.values()),
             same_full_core_contact_graph=sum(q['core_near_contacts_lost']==q['core_near_contacts_added']==0 for q in witness.values()),
             same_cross_interface_contact_graph=sum(q['cross_interface_lost']==q['cross_interface_added']==0 for q in witness.values())))
    (z.run/'collapse_audit.json').write_text(json.dumps(v,indent=2)+'\n')
    print(v['overall'])
if __name__=='__main__':main()
