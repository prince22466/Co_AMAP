"""Find a dense different-topology pair without perturbing or overlaying any pose."""
from argparse import ArgumentParser
from collections import Counter
import itertools,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from autoresearch.common.geometry import groups,bounds,grid_side
from autoresearch.common.score_official import load_sides,file_hash
from autoresearch.temp8.dotty_1.n318_campaign.projection import PIN,SIDES
from autoresearch.temp8.dotty_1.n115_material_transport.transport import wrap,routes

# Parked finished sizes, both team's archived material targets, and current
# 3body n175/n274 and associated explicitly mentioned reserved studies.
PARK={17,18,19,20,26,27,28,29,30,37,38,43,50,51,52,53,54,55,56,57,58,65,66,67,72,74,75,82,90,91,92,94,101,102,104,105,106,108,115,125,127,132,133,138,148,155,157,161,163,171,174,175,177,178,179,181,182,183,184,185,190,199,209,211,212,219,228,232,237,238,239,240,241,242,250,271,274,282,283,290,291,295,303,307,308,309,318,332,333,367,414,456,491,628,637,730,737,738,785,793,794,864,908,962,974}
DELTA=.005
RADIUS=6
EXCESS=.034
MIN_EDGE=.94
DENOM=(.025,.055)
DIST=.22
SCOPEG=1e-8

def width(P):
    x,y,a,b=bounds(P)
    return max(a-x,b-y)
def bb(P):
    h=.5*(abs(np.cos(P[:,2]))+abs(np.sin(P[:,2])))
    return P[:,:2]-h[:,None],P[:,:2]+h[:,None]

def select_window(P, w):
    lo,hi=bb(P)
    # A translated window only: no rotation, overlap, interpolation, or
    # rigid donor fusion. Clip dominated translations outside source extents.
    # Interior guard reserved to tolerate decimal serialization independently.
    W=w-2*SCOPEG
    poss=[]
    for d in (0,1):
        a,b=float(lo[:,d].min()),float(hi[:,d].max()-W)
        if b<a:vals=np.array([a])
        else:
            e=hi[:,d]-W
            vals=np.unique(np.r_[a,b,e[(a<e)&(e<b)]])
        possible=((vals[:,None]<=lo[None,:,d]+1e-11)&(vals[:,None]+W>=hi[None,:,d]-1e-11))
        poss.append((vals,possible))
    X,Xv=poss[0];Y,Yv=poss[1]
    count=Xv.astype(np.int16)@Yv.astype(np.int16).T
    r,c=np.unravel_index(count.argmax(),count.shape)
    I=np.flatnonzero(Xv[r]&Yv[c])
    return I, [float(X[r]),float(Y[c])], (int(len(X)),int(len(Y)))

def narrow(P,n,w):
    if len(P)<n:return None
    low=max(math.sqrt(n),w)
    hi=width(P)+3*SCOPEG
    if hi<=low:return hi
    if len(select_window(P,w)[0])>=n:return w
    if hi-w>EXCESS+.15:
        if len(select_window(P,w+EXCESS+.15)[0])<n:return None
        hi=w+EXCESS+.15
    for _ in range(25):
        mid=.5*(low+hi)
        if len(select_window(P,mid)[0])>=n:hi=mid
        else:low=mid
    return hi

def contacts(P):
    i,j=cKDTree(P[:,:2]).query_pairs(1.48,output_type='ndarray').T
    z=P[j,:2]-P[i,:2];a,b=P[i,2],P[j,2]
    h=.5*(1+abs(np.sin(a-b))+abs(np.cos(a-b)))
    def d(t):
        c,s=np.cos(t),np.sin(t)
        return np.maximum(abs(c*z[:,0]+s*z[:,1]),abs(-s*z[:,0]+c*z[:,1]))
    return np.c_[i,j],np.maximum(d(a),d(b))-h

def describe(P,I,E,g,eps):
    n=len(I);Q=P[I]
    J=np.full(len(P),-1,dtype=int);J[I]=np.arange(n)
    F=E[(g<=eps)&(J[E[:,0]]>=0)&(J[E[:,1]]>=0)]
    U=J[F]
    a=abs(wrap(Q[:,2]))
    bearing=np.digitize(a,np.deg2rad([5.,22.5,35.]))
    k=bearing>0; x,y=U.T
    count=np.bincount(np.sum(k[U],axis=1,dtype=int),minlength=3)
    H=[[]for _ in range(n)]
    for i,j in U:H[i].append(int(j));H[j].append(int(i))
    mix=np.bincount(U[np.sum(k[U],axis=1)==1].ravel(),minlength=n)
    tags=[(int(u),len(v),int(w))for u,v,w in zip(bearing,H,mix)]
    L=Counter((tags[i],tuple(sorted(tags[j]for j in H[i])))for i in range(n))
    ix=np.flatnonzero(k);V=U[np.sum(k[U],axis=1)==2]
    q,t=V.T
    M=coo_matrix((np.ones(2*len(q)),(np.r_[q,t],np.r_[t,q])),shape=(n,n)).tocsr()
    _,Z=connected_components(M,directed=False)
    sizes=sorted(np.unique(Z[ix],return_counts=True)[1].tolist(),reverse=True)
    return dict(n=n,tilt=int(k.sum()),bearing_counts=np.bincount(bearing,minlength=4).tolist(),edge_classes=count.tolist(),
        tilted_components=sizes,tilt_biggest_ratio=(float(sizes[0]/n)if sizes else 0.),mixed_edge_density=float(count[1]/n),
        retained_fraction=float(len(F)/max(1,int((g<=eps).sum()))),_hist=L)

def dist(A,B):
    aa,bb=A['_hist'],B['_hist'];i,j=A['n'],B['n']
    return float(1.-sum(min(aa[k]/i,bb[k]/j)for k in aa.keys()&bb.keys()))

def structure(A,B):
    diff=[]
    for p,q in zip(A,B):
        d=dist(p,q)
        t=abs(p['tilt']/p['n']-q['tilt']/q['n'])
        f=abs(p['tilt_biggest_ratio']-q['tilt_biggest_ratio'])
        e=abs(p['mixed_edge_density']-q['mixed_edge_density'])
        ok=d>=DIST and (t>=.075 or (f>=.13 and e>=.04))
        diff.append(dict(wl_tv=d,intensity_difference=t,largest_tilt_bank_difference=f,mixed_edges_per_tile_difference=e,stable_heterogeneous=ok))
    return diff

def without(d):return {k:v for k,v in d.items()if k!='_hist'}
def extract(source):
    M={}
    for n,r in groups(source):
        if n in PARK:continue
        P=np.asarray(r,float);e,g=contacts(P)
        M[n]=dict(p=P,raw=r,E=e,g=g,width=width(P))
    return M

def scan(P,base):
    evidence=[];rejected=dict(distance=0,donor_pair=0,density=0,full_near_li=0,retention=0,topology=0,no_required_narrow_width=0)
    count_n=0
    for n,raw in P.items():
        if not (32<=n<=1000)or base[n]is None:continue
        w=float(base[n])-DELTA
        if w<math.sqrt(n):continue
        L=[];C=[];count_n+=1
        for m in range(n-RADIUS,n+RADIUS+1):
            if m not in P or m==n or m<n-1:continue
            d=P[m];Q,E,g=d['p'],d['E'],d['g']
            X,O,A=select_window(Q,w)
            c=len(X); C.append((m,c))
            if c<n-1:continue
            F=[describe(Q,X,E,g,a)for a in DENOM]
            if min(x['retained_fraction']for x in F)<MIN_EDGE:
                rejected['retention']+=1;continue
            v=narrow(Q,n,w);sortv=v if v is not None else 1e5
            L.append((m,c,O,A,F,X,v))
        if len(L)<2:
            rejected['donor_pair']+=1;continue
        found=False
        for u,v in itertools.combinations(L,2):
            N=[x[6]for x in (u,v)if x[6]is not None]
            close=bool(N and min(N)-w<=EXCESS)
            dif=structure(u[4],v[4]);good=all(x['stable_heterogeneous']for x in dif)
            row=dict(n=n,incumbent=float(base[n]),test_width=w,
                donor_pair=[dict(n=x[0],retained=x[1],lowerleft=x[2],crop_events=x[3],dense_width_full_n=x[6],
                         graph=[without(z)for z in x[4]],retained_labels=x[5].astype(int).tolist())for x in (u,v)],
                donors_before_gate=C,minimum_full_n_above_gate=None if not N else max(0.,min(N)-w),
                near_width_gate=close,structural_difference=dif,topology_gate=good,pass_stage1=close and good)
            evidence.append(row)
            found=found or (close and good)
            if not good:rejected['topology']+=1
            if not close:rejected['full_near_li']+=1
    return count_n,evidence,rejected

def main():
    a=ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("sides",type=Path);a.add_argument("out",type=Path);z=a.parse_args()
    D=z.out;D.mkdir(parents=True,exist_ok=True)
    assert file_hash(z.baseline)==PIN and file_hash(z.sides)==SIDES
    Z=extract(z.baseline)
    p=dict(reference_sha=PIN,side_sha=SIDES,excludes=sorted(PARK),future_probe_shorten=DELTA,nearby_range=RADIUS,
           retained_count_min='n−1 on both legal old donors at test width',retained_near_edges_min=MIN_EDGE,
           contact_thresholds=DENOM,per_threshold_WL_TV=DIST,full_count_width_deficit_cap=EXCESS,
           no_poses_altered_or_overlaid=True)
    (D/'preregister.json').write_text(json.dumps(p,indent=2)+'\n')
    n,A,B=scan(Z,load_sides(z.sides))
    C=sorted((r for r in A if r['pass_stage1']),key=lambda r:(r['minimum_full_n_above_gate'],-min(t['wl_tv']for t in r['structural_difference']),r['n']))
    Q=sorted((r for r in A if r['topology_gate'] and r['minimum_full_n_above_gate'] is not None),key=lambda r:(r['minimum_full_n_above_gate'],r['n']))[:35]
    R=dict(spec=p,screened_owned_incumbents=n,two_dense_retained_source_pairs=len(A),passing_pairs=len(C),rejected=B,
           shortlisted=C,closest_topology_gates=Q)
    (D/'screen.json').write_text(json.dumps(R,indent=2)+'\n')
    print(n,len(A),len(C),B,flush=True)
    for r in (C or Q)[:24]:
        print(r['n'],[(v['n'],v['retained'],v['dense_width_full_n'])for v in r['donor_pair']],
            r['minimum_full_n_above_gate'],[[(round(z['wl_tv'],3)),round(z['intensity_difference'],3),round(z['largest_tilt_bank_difference'],3),round(z['mixed_edges_per_tile_difference'],3)]for z in r['structural_difference']],flush=True)
if __name__=='__main__':main()
