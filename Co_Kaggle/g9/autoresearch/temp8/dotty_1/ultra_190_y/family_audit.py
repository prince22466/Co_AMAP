"""Recheck nominal zero-angle slices, robust-family caps and archived 2-D apertures."""
import argparse,io,itertools,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_flow
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify
from ..ultra_318.strike import verts,fold,intra
from .aperture import (EPS,Aperture,one_core,standard13,chord_credit,whole_core_cap,clique_cover,eroded_polygons)

def marker_edges(P,X,Y,s0):
    Q=np.array(np.meshgrid(X,Y,indexing='ij')).reshape(2,-1).T
    V=Q[:,None,:]-P[None,:,:2]
    theta=P[:,2];c=np.cos(theta);s=np.sin(theta)
    z=abs(V[:,:,0]*c+V[:,:,1]*s)
    u=abs(-V[:,:,0]*s+V[:,:,1]*c)
    return (~np.any(np.maximum(z,u)<s0*.5-2*EPS,axis=1)).reshape(len(X),len(Y))

def capacity(P,X,Y,L,effective_side):
    # For exact axial core squares the cross section is exactly the side
    # inside the projected interval and zero at either boundary, which is
    # a favorable relaxation rather than a divide-by-zero convention.
    a=fold(P[:,2]);s=np.sin(a);c=np.cos(a)
    def chord(xx,dim):
        x=abs(xx[:,None]-P[:,dim])/effective_side
        h=(c+s)*.5
        raw=np.divide(h[None,:]-x,(c*s)[None,:],out=np.zeros_like(x),where=(s>1e-12)[None,:])
        return effective_side*np.where(s[None,:]>1e-12,
            np.minimum(np.maximum(0.,raw),(1./c)[None,:]),(x<.5).astype(float)).sum(axis=1)
    nx,ny=len(X),len(Y)
    A=np.zeros((nx+ny+2,nx+ny+2),dtype=np.int32)
    A[0,1:nx+1]=np.floor(L-chord(X,0)+3e-7).astype(int)
    A[1:nx+1,nx+1:nx+ny+1]=marker_edges(P,X,Y,effective_side)
    A[nx+1:nx+ny+1,-1]=np.floor(L-chord(Y,1)+3e-7).astype(int)
    assert np.min(A)>=0
    return len(P)+int(maximum_flow(csr_array(A),0,len(A)-1).flow_value)

def audit_clique(A,cliques):
    assert sorted(j for h in cliques for j in h)==list(range(len(A)))
    for C in cliques:
        for i,j in itertools.combinations(C,2):
            x=A[i];y=A[j]
            if np.all(x[:2]==y[:2]):continue
            u=np.maximum(x[4:]-y[2:4],y[4:]-x[2:4])
            assert max(u)<1-2*EPS

def lower(path,L):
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
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('source',type=Path);a.add_argument('out',type=Path);args=a.parse_args()
    base=json.loads(args.source.read_text())
    res=[]
    ov=Aperture()
    try:
        for target in base:
            L=target['L'];X=standard13(L);shift=.015;tau=math.radians(1.0);s0=1-2*(math.sqrt(2)*shift+tau/math.sqrt(2)+EPS)
            assert np.max(np.diff(np.r_[0.,X,L]))<1.
            rows=[];zero_pairs=0;zero_min=1e30;detail_count=0;perturb_max=-1.
            for row in target['rows']:
                P,meta=one_core(L,row['tag'])
                assert len(P)==row['core'] and intra(P)>=2e-8
                a=fold(P[:,2]);z=P[a<1e-12]
                if len(z):
                    margin=abs(abs(X[:,None,None]-z[None,:,:2])-.5)
                    zero_pairs+=int(margin.size)
                    zero_min=min(zero_min,float(np.min(margin)))
                s=capacity(P,X,X,L,1.)
                assert s==row['standard_flow'],(s,row['standard_flow'],row['tag'])
                flow_min=capacity(P,X,X,L,s0)
                c,d=chord_credit(P,tau,L)
                m=min(flow_min,c)
                rows.append(dict(tag=row['tag'],core=len(P),nominal=s,common_footprint_flow=flow_min,
                                 chord_bound=c,total_motion_cap=m))
                if 'aperture_checks' in row:
                    detail_count+=1
                    for old in row['aperture_checks']:
                        u,T=old['shift'],old['rotation']
                        e,opt,n,area,_=ov.overlay(P,L,u,T,X,X,get_sites=False)
                        by_flow,_=whole_core_cap(P,X,X,L,e,u,T)
                        assert len(opt)==old['options'] and abs(area-old['free_center_area'])<1e-9 and n==old['free_center_components']
                        assert np.max(abs(opt-np.asarray(old['option_extents'])),initial=0.)<5e-10
                        assert by_flow+len(P)==old['flow_cap']
                        audit_clique(opt,old['clique_cover'])
                        assert len(P)+len(old['clique_cover'])==old['clique_cap']
                        if u>0:
                            perturb_max=max(perturb_max,old['total_cap'])
            assert zero_min>1e-10
            q=target['actual']
            r=dict(L=L,checked=len(rows),nominal_zero_angle_sections_checked=zero_pairs,
                   nearest_axis_slice_boundary_distance=zero_min,n_robust_motion_cap=max(x['total_motion_cap'] for x in rows),
                   n_survivors=sum(x['total_motion_cap']>=190 for x in rows),aperture_rechecks=detail_count*2,
                   refined_robust_upper=perturb_max,physical_lower=lower(args.source.parent/q['file'],L),rows=rows)
            res.append(r)
            print(L,r['checked'],'motion cap',r['n_robust_motion_cap'],'zero sectors',zero_pairs,'minimum distance',zero_min,
                  'apertures replayed',r['aperture_rechecks'],flush=True)
            args.out.write_text(json.dumps(res,indent=2)+'\n')
    finally:ov.close()
if __name__=='__main__':main()
