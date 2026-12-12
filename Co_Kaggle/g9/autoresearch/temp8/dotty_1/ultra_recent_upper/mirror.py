"""Owned-coordinate, finite no-fit original/reflected bank overlay. No public poses."""
from __future__ import annotations
import argparse, itertools, json, math
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from autoresearch.common.geometry import groups
from ..ultra_clarke.diagnostic import points,center,physical,saved,sha
from .score import PIN,V20

QEPS=2e-8
PADCROP=3e-7
PHASE=(-.085,-.04,-.0175,-.006,-.0015,0.,.0015,.006,.0175,.04,.085)
MODES=('same','diagonal','antidiagonal')
WIDTHS=(17.77817450,17.776881389306)

def oriented(P,mode):
    if mode=='same':return P.copy()
    T=P.copy()
    if mode=='diagonal':
        T[:,:2]=P[:,[1,0]];T[:,2]=math.pi/2-P[:,2]
    else:
        T[:,:2]=-P[:,[1,0]];T[:,2]=-math.pi/2-P[:,2]
    # The reflected first edge, plus the reflected second, defines the
    # square; modulo 90° changes vertex order, never its set.
    T[:,2]=(T[:,2]+math.pi/4)%(math.pi/2)-math.pi/4
    return T

def half(p):return .5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))

def phases(P,L,cap=25):
    rad=half(P)
    val=[]
    for a in range(2):
        value=np.r_[P[:,a]+rad-L/2, P[:,a]-rad+L/2]
        V=np.r_[PHASE,value, value-QEPS, value+QEPS]
        V=V[(abs(V)<=.085+QEPS)]
        good=abs(P[:,a][None,:]-V[:,None])+rad<=L/2-PADCROP
        K={}
        for i,v in enumerate(V):
            if not np.any(good[i]):continue
            bits=np.packbits(good[i]).tobytes()
            z=(abs(v),v,good[i])
            if bits not in K or z[0]<K[bits][0]:K[bits]=z
        order=sorted(K.values(),key=lambda z:(-int(z[2].sum()),z[0],z[1]))
        val.append(order[:16])
    choices={}
    for A,B in itertools.product(*val):
        x,y=A[1],B[1]
        rows=np.flatnonzero(A[2]&B[2])
        M=tuple(rows)
        z=(-len(M),float(max(abs(x),abs(y))),float(x),float(y))
        if M not in choices or z<choices[M]:choices[M]=z
    C=sorted(choices.items(),key=lambda z:(z[1],z[0]))[:cap]
    ret=[]
    for m,(_neg,_abs,a,b) in C:
        Q=P[list(m)].copy();Q[:,:2]-=[a,b]
        v=points(Q)
        assert np.max(abs(v))<=L/2-PADCROP+1e-10
        ret.append((Q,[-a,-b],list(map(int,m))))
    return ret,dict(axis_registrations=list(map(len,val)),unique_crops=len(choices),
                    finite_cross_crop_limit=cap,lo_phase=-.085,hi_phase=.085)

def pair_gaps(a,b,i,j):
    t=a[i,2];s=b[j,2]
    z=b[j,:2]-a[i,:2]
    prox=np.stack((t,t+math.pi/2,s,s+math.pi/2),axis=1)
    val=np.max(abs(np.cos(prox)*z[:,0,None]+np.sin(prox)*z[:,1,None]),axis=1)
    return val-.5*(1+abs(np.cos(t-s))+abs(np.sin(t-s)))

def cross(A,B):
    ia,ib=cKDTree(A[:,:2]),cKDTree(B[:,:2])
    ix=ia.sparse_distance_matrix(ib,1.416,output_type='coo_matrix')
    i,j=ix.row,ix.col
    gap=pair_gaps(A,B,i,j)
    return i,j,gap

def match(A,B,i,j):
    m=len(A);n=len(B)
    F=csr_matrix((np.ones(len(i),dtype=np.int8),(i,j)),shape=(m,n));F.sort_indices()
    P=maximum_bipartite_matching(F,perm_type='column')
    assert len(P)==m
    right=np.full(n,-1)
    for a,b in enumerate(P):
        if b>=0:
            assert right[b]<0
            right[b]=a
    from collections import deque
    left_seen=P<0;right_seen=np.zeros(n,bool)
    queue=deque(np.flatnonzero(left_seen))
    while queue:
        a=queue.popleft()
        for b in F.indices[F.indptr[a]:F.indptr[a+1]]:
            if b==P[a] or right_seen[b]:continue
            right_seen[b]=True
            c=right[b]
            if c>=0 and not left_seen[c]:
                left_seen[c]=True;queue.append(c)
    Z1=np.flatnonzero(left_seen);Z2=np.flatnonzero(~right_seen)
    # Verify both lower and upper combinatorial bounds without trusting
    # solver status: all edges covered, and k disjoint matching pairs.
    assert not np.any(left_seen[i]&(~right_seen[j]))
    size=int(np.sum(P>=0))
    assert m+n-size==len(Z1)+len(Z2)
    assert np.count_nonzero(~left_seen)+np.count_nonzero(right_seen)==size
    return Z1,Z2,size

def overlay(A,B):
    i,j,G=cross(A,B)
    strict=G<QEPS
    loose=G<-QEPS
    x,y,a=match(A,B,i[strict],j[strict])
    X,Y,b=match(A,B,i[loose],j[loose])
    return len(x)+len(y),len(X)+len(Y),x,y,dict(strict_edges=int(strict.sum()),outer_edges=int(loose.sum()),uncertain_edges=int((strict&~loose).sum()),matched=[a,b])

def control(out):
    L=2+math.sqrt(.5)+3e-6
    a=L*.5-.5-2*PADCROP
    Q=np.asarray([[-a,-a,0.],[a,-a,0.],[-a,a,0.],[0.,0.,math.pi/4]])
    C=[]
    for mode in ('same','antidiagonal'):
        R=oriented(Q,mode)
        s,u,i,j,d=overlay(Q,R)
        W=saved(np.r_[Q[i],R[j]],out/f'control_{mode}_{s}.csv')
        C.append(dict(mode=mode,strict=s,optimistic=u,detail=d,witness=W))
    assert C[0]['strict']==C[0]['optimistic']==4
    assert C[1]['strict']==C[1]['optimistic']==5
    assert all(x['witness']['accepted'] for x in C)
    return C

def geometry(P,L,mode,out):
    A,diag=phases(P,L)
    B,dia2=phases(oriented(P,mode),L)
    records=[]
    best=None
    for A0,B0 in itertools.product(A,B):
        Q,pos,ids=A0
        T,pb,ib=B0
        low,up,i,j,g=overlay(Q,T)
        key=(low,-max(len(Q),len(T)),min(len(i),len(j)),up)
        if best is None or key>best[0]:
            best=(key,np.r_[Q[i],T[j]],tuple([ids[int(z)] for z in i]),tuple([ib[int(z)] for z in j]),pos,pb)
        row=dict(a=len(Q),b=len(T),strict=low,outer=up,independent_a=len(i),independent_b=len(j),
             pos_a=pos,pos_b=pb,**g)
        records.append(row)
    sd,W,x,y,one,two=best
    va=points(W)
    gap=L/2-float(abs(va).max())
    assert gap>=PADCROP-1e-10
    fit=saved(W,out/f'n299_{mode}_{L:.9f}_{len(W)}.csv')
    assert fit['accepted'],fit
    assert fit['verified_width']<L
    return dict(width=L,mode=mode,registrations=[diag,dia2],checked=len(records),best_guarded=int(sd[0]),
        optimistic_upper_max=max(r['outer'] for r in records),bank_bound_max=max(max(r['a'],r['b']) for r in records),
        max_uncertain_edges=max(r['uncertain_edges'] for r in records),
        trials_with_two_bank_gain=sum(r['strict']>max(r['a'],r['b']) for r in records),
        best_origin_count=[len(x),len(y)],labels=[x,y],shifts=[one,two],
        actual_wall_margin=gap,best_verified=fit,record=records)

def run(source,out):
    assert sha(source)==PIN and sha(Path('autoresearch/common/official_v20.ipynb'))==V20
    # Never use the target n298 or n264 coordinate rows as inputs.
    raw=next(rows for n,rows in groups(source) if n==299)
    P0=np.asarray(raw,float)
    P,info=physical(P0)
    P[:,:2]*=1+3e-9
    P,old=center(P)
    ctl=control(out)
    ref=saved(P,out/'owned_n299_started.csv')
    assert ref['accepted']
    R=dict(pose_scope='only unchanged pinned S13 n299 input coordinates and analytic n4/n5',
           source=ref,source_geometry_width=float(center(P0)[1]),source_hash=PIN,v20=V20,
           controls=ctl,tests=[])
    for L,mode in itertools.product(WIDTHS,MODES):
        c=geometry(P,L,mode,out)
        R['tests'].append(c)
        (out/'mirror_receipt.json').write_text(json.dumps(R,indent=2)+'\n')
        print(L,mode,c['checked'],c['best_guarded'],c['optimistic_upper_max'],c['bank_bound_max'],c['best_origin_count'],c['best_verified']['verified_width'],flush=True)
    return R

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("s13",type=Path);a.add_argument("out",type=Path)
    p=a.parse_args();p.out.mkdir(exist_ok=True,parents=True);run(p.s13,p.out)
