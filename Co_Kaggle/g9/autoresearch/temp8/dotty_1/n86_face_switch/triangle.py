"""Audit the nonselected third edge of the archived two-event n86 corner fork."""
import argparse, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.n115_material_transport.transport import wrap
from autoresearch.temp8.dotty_1.n92_collective.collective import center
from autoresearch.temp8.dotty_1.n86_face_switch.branch import axes,alt,half,W,WALL,DEF,PAIR,MOTION,SOURCE,save,sha

def test(p,event):
    ids=sorted({i for k in event for i in k})
    assert len(ids)==3
    k=next((i,j)for ii,i in enumerate(ids)for j in ids[ii+1:]if (i,j)not in event)
    def row(edge,n):
        i,j=(ids.index(k)for k in edge)
        R=np.zeros((3,2));R[i]=-n;R[j]=n;return R.ravel()
    c=[];b=[]
    for a in event:
        Q=axes(p,*a);s,t=Q[0],alt(Q)
        c.extend([row(a,s[0]),row(a,-t[0])])
        b.extend([s[1]+DEF-4e-8,-t[1]-PAIR])
    C=np.asarray(c);v=np.asarray(b)
    ps=p[ids]
    lo=np.maximum(ps[:,:2]-MOTION,half(ps[:,2])[:,None]-W/2+WALL).ravel()
    hi=np.minimum(ps[:,:2]+MOTION,W/2-half(ps[:,2])[:,None]-WALL).ravel()
    rec=[]
    for n,h,g,i,j,s in axes(p,*k):
        u=row(k,n)
        z=linprog(-u,A_ub=C,b_ub=v,bounds=list(zip(lo,hi)),method='highs',
                  options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert z.success
        y=np.maximum(-z.ineqlin.marginals,0.)
        e=u-y@C
        # Any feasible center in the bounded box obeys this explicit dual/residual inequality.
        upper=float(y@v+np.maximum(e*lo,e*hi).sum()-h+2e-8)
        witnessed=float(u@z.x-h)
        assert upper>=witnessed-4e-10
        rec.append(dict(axis_owner=i,axis=j,sign=s,normal=n.tolist(),candidate_signed_gap=witnessed,
                        guarded_upper_signed_gap=upper,nonnegative_multipliers=y.tolist(),box_residual=e.tolist()))
    U=max(q['guarded_upper_signed_gap']for q in rec)
    return dict(event=event,all_material_ids=ids,third_edge=k,certified_largest_signed_gap_upper=U,
                excludes_true_triple=bool(U<0),faces=rec)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("result",type=Path);z=a.parse_args()
    assert sha(z.baseline)==SOURCE
    p=center(np.asarray(next(r for n,r in groups(z.baseline)if n==86),float));p[:,2]=wrap(p[:,2])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected')
        T=[test(p,J)for J in (((72,75),(72,74)),((71,73),(62,71)))]
    save(z.result,dict(scope='at original orientations and explicit 0.34 per-axis movement, exact new face and old face forced inactive; independent hard test of all eight true third-edge SAT directions',tests=T))
    print([(a['third_edge'],a['certified_largest_signed_gap_upper'])for a in T])
if __name__=='__main__':main()
