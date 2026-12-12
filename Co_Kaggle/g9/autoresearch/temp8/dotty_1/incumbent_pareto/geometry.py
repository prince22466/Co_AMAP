"""Read-only geometric source and sealed-recovery gate for one n101 experiment."""
from argparse import ArgumentParser
import json,math
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from autoresearch.common.geometry import groups,bounds
from autoresearch.common.score_official import file_hash
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,wrap
from autoresearch.temp8.dotty_1.n92_collective.collective import center,contact
from autoresearch.temp8.dotty_1.n92_lobes.topology_audit import peak,CORNERS
from .rank import PIN

def inventory(P):
    t=abs(wrap(P[:,2]));tilt=t>.20; G=sorted(contact(P,1e-5));typed=[sum([tilt[i],tilt[j]])for i,j in G]
    E=[(i,j)for (i,j),k in zip(G,typed)if k==2]
    i,j=np.array(E,dtype=int).T
    M=coo_matrix((np.ones(2*len(i)),(np.r_[i,j],np.r_[j,i])),shape=(len(P),len(P))).tocsr()
    _,V=connected_components(M,directed=False)
    return dict(angle_histogram_deg={str(float(a)):int(c) for a,c in zip(*np.unique(np.round(np.rad2deg(t),6),return_counts=True))},
        upright_upright_contacts=typed.count(0),cross_interface_contacts=typed.count(1),tilted_tilted_contacts=typed.count(2),
        tilted_component_sizes=sorted(np.unique(V[tilt],return_counts=True)[1].tolist(),reverse=True),
        exact_support_bbox=list(map(float,bounds(P))),numerical_chord_peaks=[peak(P,a)for a in (0,1)])
def strip(P,a,x):
    t=P[:,2];u=np.c_[np.cos(t),np.sin(t)];v=np.c_[-u[:,1],u[:,0]]
    V=P[:,None,:2]+CORNERS[None,:,0,None]*u[:,None,:]+CORNERS[None,:,1,None]*v[:,None,:]
    U=np.roll(V,-1,axis=1)
    X=x[:,None,None]
    p,q=V[None,:,:,a],U[None,:,:,a]
    y,z=V[None,:,:,1-a],U[None,:,:,1-a]
    hit=((p<X)&(X<q))|((q<X)&(X<p))
    with np.errstate(divide='ignore',invalid='ignore'):
        pts=y+(X-p)/(q-p)*(z-y)
    lo=np.where(hit,pts,np.inf).min(axis=2);hi=np.where(hit,pts,-np.inf).max(axis=2)
    return np.where(hit.sum(axis=2)==2,hi-lo,0.)
def source_only_selection(D,reference):
    R=D['raw'];P=D['center'];t=abs(wrap(P[:,2]))>.20; x=np.linspace(-5.3,5.3,503)+2.35e-9
    # Always choose from each true material independently; use both load axes
    # because a unit deletable at one front need not unblock the other.
    relief=np.zeros(len(P)); max_single=np.zeros((len(P),2))
    for k in (0,1):
        H=strip(P,k,x);level=H.sum(axis=1);ex=np.maximum(level-reference,0.)
        relief+=np.minimum(H,ex[:,None]).sum(axis=0)*(x[1]-x[0])
        max_single[:,k]=(level[:,None]-H).max(axis=0)
    seq=[]
    for group in ('tilted','axis'):
        I=np.flatnonzero(t if group=='tilted' else ~t)
        for i in sorted(I,key=lambda q:(-relief[q],q)):
            if any(np.linalg.norm(P[i,:2]-P[j,:2])<1.38 for j,_,_,_,_ in seq):continue
            Q=R[:i]+R[i+1:];v=routes(101,Q); assert all(z['side']for z in v.values())
            b=max(float(z['side'])for z in v.values())
            assert b-reference>.05
            rec=dict(id=int(i),group=group,control_routes=v,exact_start_side=b,
                sampled_chord_relief=float(relief[i]),sampled_remaining_chord_peak=max_single[i].tolist(),
                recovery_gate_90=reference+.1*(b-reference))
            seq.append((i,group,rec,P[i,:2],float(relief[i])))
            if sum(a[1]==group for a in seq)==4:break
    return [s[2]for s in seq]
def main():
    a=ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("out",type=Path);z=a.parse_args()
    assert file_hash(z.baseline)==PIN
    look={}
    for n,r in groups(z.baseline):
        if n>291:break
        if n in (101,102,291):look[n]=dict(raw=r,center=center(np.asarray(r,float)),route=routes(n,r))
    ref=max(float(x['side'])for x in look[101]['route'].values())
    H=look[291]['center'].copy();H[:,:2]*=1+5e-8
    guarded=routes(291,[tuple(format(t,'.17g')for t in p)for p in H]);assert all(t['side']for t in guarded.values())
    A=dict(scope='geometry diagnostics and future experiment gate only; no proposal or fit ran',S13_SHA=PIN,
        source_geometry={n:dict(routes=v['route'],**inventory(v['center']))for n,v in look.items()},
        n291_guarded_shadow_routes=guarded,
        future_gate=dict(exclusive_goal=101,sealed_solver_receives='n102-only coordinate file plus exact numerical n101 control side; no n101 or n291 coordinates',
            pair_count=8,seed=82101191,source_count=102,drop_selection='four tilted plus four axis, disjoint spatial role, prioritize coverage of overloaded true polygon shell slices',
            mechanism='use PCA along n102 major tilted-bank axis to nominate two separated interface fronts in opposite outer quartiles. Across them exchange orientation roles collectively: per front 3 tilted labels become near-axis and 1 axis label becomes skew because it can support the vacated seam. Choose the simultaneous partners using shared true-chord relief, then all poses free. True 101 full squares throughout, no new units, no held signed face or fixed module.',
            actual_role_change_gate='irrespective of objective merit, require at least four of the targeted 8 orientation changes survive (folded angle threshold .20 rad) and >=8 root near-contact incidences changed, or exclude mechanism claim. Soft proposals not represented as a nonoverlapping physical path.',
            total_budget='8 matched pairs, 4 walls per arm, <=1500 native true-unit loss evaluations per arm, evaluate each exact narrowest; no transfer after failed gate.',
            compare='same deletion, start, per-bank source/target angle inventory, release count, displacement RMS, exact loss/iterations. Matched arm scrambles exchange partner correspondence locally, not the bearings.',
            required='all four saved-file routes and 90% of real legal width improvement in at least one treatment. Treatment must beat its paired comparator by >.001 on two masks, with comparator widths exact. Production evidence only if shortest exact side strictly beats S13; meaningful checkpoint -.005, conditional material target -.01.',
            interpretation='Current geometric analyst read existing S13 n101, which is not an allowed solver input; future recoverer tests from a sealed pose source. No soft residuals or hypothetical side count as a score.',
            candidate_source_tree='8 fixture masks below; no production allocation without parent board reservation',
            drops=source_only_selection(look[102],ref)))
    (z.out).write_text(json.dumps(A,indent=2)+'\n')
    print([(d['id'],d['group'],d['exact_start_side'],d['recovery_gate_90'],d['sampled_chord_relief']) for d in A['future_gate']['drops']])
if __name__=='__main__':main()
