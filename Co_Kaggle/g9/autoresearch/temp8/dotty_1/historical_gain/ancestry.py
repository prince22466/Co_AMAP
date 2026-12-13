"""Audit owned PR #284 integer-border ancestry without exporting any poses."""
from argparse import ArgumentParser
from decimal import Decimal,localcontext
from pathlib import Path
import hashlib,json,math
import numpy as np
from scipy.spatial import cKDTree
from autoresearch.common.geometry import groups,bounds
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,wrap

# Nominees from S3→S4 historical scalar widths and t*(2*floor(L)+t)
# capacities. Exact coordinate ancestry is tested rather than assumed.
FAMILIES={26:[37,50],65:[82,101],102:[123,146],228:[259,292],
    401:[442,485,530,577],404:[445,488],489:[534,581],730:[785,842],
    735:[790,847],901:[962]}
H=2e-6
A=2e-7

def match(old,new):
    V=old.copy();U=new.copy();T=cKDTree(U[:,:2])
    a=wrap(V[:,2]);b=wrap(U[:,2])
    w=np.flatnonzero(abs(a)>.002)
    j=int(w[len(w)//2])if len(w)else 0
    best=None
    for s in(-1,1):
        for k in range(4):
            q=k*math.pi/2
            J=np.array([[math.cos(q),-math.sin(q)],[math.sin(q),math.cos(q)]])
            xy=(V[:,:2]*[1,s])@J.T
            ang=s*a+q
            cand=np.flatnonzero(abs(wrap(b-ang[j]))<A)
            for i in cand:
                move=U[i,:2]-xy[j]
                ds,ix=T.query(xy+move,k=1)
                ok=(ds<=H)&(abs(wrap(U[ix,2]-ang))<A)
                cnt=len(np.unique(ix[ok]))
                err=float(ds[ok].max(initial=0.)); rank=(cnt,-err)
                if best is None or rank>best[0]:
                    chosen=np.unique(ix[ok]); remaining=np.setdiff1d(np.arange(len(U)),chosen)
                    best=(rank,dict(matched=cnt,old_count=len(V),target_count=len(U),
                        exact_shape_containment_with_tolerances=cnt==len(V),maximum_matched_center_error=err,
                        max_matched_angle_error=float(abs(wrap(U[ix[ok],2]-ang[ok])).max(initial=0.)),
                        remaining=len(remaining),remaining_upright=int(np.count_nonzero(abs(b[remaining])<A)),
                        square_rotation_quarters=k,reflection=s==-1))
                    if cnt==len(V) and err<2e-12:return best[1]
    return best[1] if best else None

def exact_fixture(path,tag):
    [(n,u)]=list(groups(path));r=routes(n,u)
    assert all(t['side']for t in r.values()), (tag,r)
    return dict(count=n,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),routes=r,
                conservative_side=str(max(Decimal(x['side'])for x in r.values())))

def main():
    a=ArgumentParser(description=__doc__);a.add_argument("slices",type=Path);a.add_argument("out",type=Path);z=a.parse_args()
    facts=[]
    holders={}
    for m,children in FAMILIES.items():
        [(n,raw)]=list(groups(z.slices/f's3_{m}.csv'));assert n==m
        P=np.asarray(raw,float);bb=bounds(P);L=max(bb[2]-bb[0],bb[3]-bb[1]);q=math.floor(L)
        for k in children:
            p=z.slices/f's4_{k}.csv';[(j,dst)]=list(groups(p));assert j==k
            Q=np.asarray(dst,float);cc=bounds(Q);v=max(cc[2]-cc[0],cc[3]-cc[1]);t=round(v-L)
            A0=match(P,Q)
            row=dict(donor=m,descendant=k,side_delta_float=v-L,rings=t,exact_integer_frame_capacity=m+t*(2*q+t),
                child_slice_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),**A0)
            assert m+t*(2*q+t)==k
            row['frame_verified_geometrically']=bool(A0['exact_shape_containment_with_tolerances'] and A0['remaining_upright']==t*(2*q+t))
            facts.append(row)
        holders[m]=dict(rings=[x['rings']for x in facts if x['donor']==m],donor_slice_sha256=hashlib.sha256((z.slices/f's3_{m}.csv').read_bytes()).hexdigest())
    # No target poses ever go to a downstream solver. Only these pinned
    # scalar scores and source SHA(s) are exported from the temporary files.
    f={k:exact_fixture(z.slices/f'{k}.csv',k)for k in ('s3_901','s3_962','s4_962')}
    with localcontext()as c:
        c.prec=55
        b=Decimal(f['s3_962']['conservative_side']);w=Decimal(f['s4_962']['conservative_side'])
        ms=dict(known_side_gain=str(b-w),real_known_metric_gain=str((b-w)/Decimal(962).sqrt()),
               sealed_90_percent_gate=str(b-Decimal('0.9')*(b-w)),proposed_fixture='S3-only donor pool, optionally includes old wider n962 as matched control; S4 n962 public artifact poses sealed from fitter',
               status='proof-of-transfer calibration only, not a new n962 goal, not generalization.')
    D=dict(evidence_scope='Only independently generated early S3/S4 slices (PR #284), no public geometry archive; no poses exported;',
       center_tolerance=H,bearing_tolerance=A,root_sources=holders,verified_ancestor_count=len({t['donor']for t in facts if t['frame_verified_geometrically']}),
       target_checks=facts,n962=dict(controls=f,gain=ms))
    z.out.write_text(json.dumps(D,indent=2)+'\n')
    print([(a['donor'],a['descendant'],a['matched'],a['remaining_upright'],a['frame_verified_geometrically'])for a in facts])
    print(D['n962']['gain'])
if __name__=='__main__':main()
