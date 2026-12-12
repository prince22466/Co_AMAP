"""Measure the best weak S13 pair without moving/fitting any donor labels."""
from argparse import ArgumentParser
import itertools,json,math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups,bounds
from autoresearch.common.score_official import file_hash,load_sides
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,wrap
from autoresearch.temp8.dotty_1.n92_collective.collective import center,shear
from autoresearch.temp8.dotty_1.incumbent_pareto.geometry import strip,CORNERS
from .screen import PIN,SIDES,DELTA,DENOM,select_window,contacts,describe,without,narrow,structure
from .frontier import crop_audit

N=264
DONOR=(263,265)
A=np.linspace(-math.pi/4,math.pi/4,12,endpoint=False)
DX=.228

def pure_aperture(P,W):
    # Finite direct support evaluation on one static donor. Neither donor
    # nor entrant coordinates are fitted; no minimizer or repair is invoked.
    q=center(P)
    X=np.arange(-W/2+.24,W/2-.20,DX)
    S=np.array(list(itertools.product(X,X,A)))
    num=[];pool=[]
    for i in range(0,len(S),384):
        v=shear.clearance(q,S[i:i+384],W)
        k=np.flatnonzero(v>=.35)
        pool.extend((float(v[j]),S[i+j].copy())for j in k)
        num.append(len(v))
    pool.sort(key=lambda t:-t[0]);tops=[]
    for v,z in pool:
        if not any(np.linalg.norm(d[:2]-z[:2])<1.6 for _,d in tops):
            tops.append((v,z))
        if len(tops)==8:break
    dv=np.linspace(-.11,.11,11);da=np.linspace(-.067,.067,11)
    test=np.array(list(itertools.product(dv,dv,da)))
    score=[float(shear.clearance(q,test+z,W).max())for _,z in tops]
    return dict(predeclared_grid_ranges='dx=.228, 12 folded angles, eight disjoint top sectors, fixed 11^3 local designs',
                number_scored=int(sum(num))+len(tops)*len(test),detected_sector_count=len(tops),
                sector_best_sampled_entrant_sides=score,global_stmt='not a continuous upper bound; old geometry never shifted except fixture centering',
                max_sampled_entrant_side=max(score,default=0.))

def min_wall_cover(lo,hi,W):
    C=[]
    for d in (0,1):
        a,b=float(lo[:,d].min()),float(hi[:,d].max()-W)
        if b<=a:vals=np.array([a])
        else:
            e=hi[:,d]-W
            vals=np.unique(np.r_[a,b,e[(a<e)&(e<b)]])
        C.append((vals[:,None]<=lo[None,:,d]+3e-11)&(vals[:,None]+W>=hi[None,:,d]-3e-11))
    return int(np.max(C[0].astype(np.int16)@C[1].astype(np.int16).T))

def guarded(P,W):
    t=abs(wrap(P[:,2]));rows=[]
    for aa in (0.,.025,.05,.10):
        g=np.maximum(t-aa,0.)
        h=.5*(np.cos(g)+np.sin(g))
        L=P[:,:2]-h[:,None];R=P[:,:2]+h[:,None]
        for x in (0.,.002,.004,.005,.006,.010):
            m=min_wall_cover(L,R,W+2*x)
            rows.append(dict(angle_guard=aa,per_axis_center_guard=x,uniform_guarded_material_upper=m,
                required_center_guard_breakers=max(0,N-m)))
    return rows

def chord_drop(P,W):
    t=P[:,2];u=np.c_[np.cos(t),np.sin(t)];v=np.c_[-u[:,1],u[:,0]]
    V=P[:,None,:2]+CORNERS[None,:,0,None]*u[:,None,:]+CORNERS[None,:,1,None]*v[:,None,:]
    rows=[]
    for a in range(2):
        knots=np.unique(V[:,:,a])
        X=np.r_[knots-2e-10,knots+2e-10]
        H=strip(P,a,X)
        k=H.sum(1)
        rows.append(dict(axis=a,knot_count=len(knots),whole_load=float(k.max()),without_each=(k[:,None]-H).max(axis=0)))
    g=np.stack([x['without_each']for x in rows]);v=g.max(0);j=int(np.argmin(v))
    return dict(whole_axes=[d['whole_load']for d in rows],best_single_drop_both_axes_max=float(v[j]),
                 best_drop_id_zero_based=j,both_axes_for_that_drop=g[:,j].tolist(),
                 area_load_over_test_width=float(v[j]-W),
                 note='one-sided explicit polygon chord evaluation at true vertex knots; no pose changes or proof after movement')

def main():
    a=ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("sides",type=Path);a.add_argument("out",type=Path);z=a.parse_args()
    assert file_hash(z.baseline)==PIN and file_hash(z.sides)==SIDES
    base=load_sides(z.sides);W=float(base[N])-DELTA
    groups0={}
    for n,r in groups(z.baseline):
        if n>max(DONOR):break
        if n not in DONOR:continue
        P=np.asarray(r,float);e,g=contacts(P)
        groups0[n]=dict(p=P,raw=r,E=e,g=g)
    result=[]
    graphs=[]
    for n in DONOR:
        t=groups0[n];P=t['p'];I,o,v=select_window(P,W)
        x,o2,v2=select_window(P,W+.020)
        F=[describe(P,x,t['E'],t['g'],a)for a in DENOM];graphs.append(F)
        result.append(dict(n=n,source_route=routes(n,t['raw']),cropped_at_gate=len(I),
            retained_at_gate=[without(describe(P,I,t['E'],t['g'],a))for a in DENOM],
            shortest_retains_n=narrow(P,N,W),shortest_retains_n_minus_one=narrow(P,N-1,W),
            target_crop_saved_route_audit=crop_audit(t,I,W),
            retained_at_plus_020=[without(r)for r in F],plus_020_route_audit=crop_audit(t,x,W+.02)))
    A1,A2=groups0[DONOR[0]],groups0[DONOR[1]]
    R=dict(n=N,scope='post-screen diagnostic on best relaxed exemplar only; no coordinates generated, fitted or overlaid; no gate override',
        W=W,incumbent=float(base[N]),sources=result,heterogeneity_near_width=structure(*graphs),
        low_source_fixed_static_aperture=pure_aperture(A1['p'],W),
        higher_source_min_motion_given_single_deletion=guarded(A2['p'],W),
        higher_source_full_polygon_chord_after_best_single_deleted=chord_drop(A2['p'],W))
    z.out.write_text(json.dumps(R,indent=2)+'\n')
    print(R['low_source_fixed_static_aperture'])
    print(R['higher_source_full_polygon_chord_after_best_single_deleted'])
    print([x for x in R['higher_source_min_motion_given_single_deletion']if x['angle_guard']in (0.,.05)])
if __name__=='__main__':main()
