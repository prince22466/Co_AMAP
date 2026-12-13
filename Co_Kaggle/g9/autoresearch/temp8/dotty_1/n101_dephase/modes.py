"""Warm n101 tilted-perimeter dephasing with neighbor support response."""
from argparse import ArgumentParser
import itertools,json,hashlib,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.incumbent_pareto.geometry import strip
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact,wrap,gaps
from autoresearch.temp8.dotty_1.n92_collective.collective import center,contact,shear
from autoresearch.temp8.dotty_1.n92_lobes.topology_audit import peak
from autoresearch.temp8.dotty_1.n101_recovery.run import stage,REF
from autoresearch.temp8.dotty_1.n242_active.active import BASE,repair,data

N=101
SEED=91015661
MODES=('saddle','stair','counterbend')
LEVELS=(.063,.104,.158)
WALLS=(10.572,10.547,REF,10.530533906,10.525533906)
CALLS=(185,245,325,380,445)
TRACK=.034
GP=.245
HIT=np.linspace(-5.272,5.272,231)+1.4e-7
Arms=('coherent','scrambled','zero')
ONE=np.ones(N)
ZERO=np.zeros(N)

def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rec(f,v):f.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

def find_contact(P):
    S=abs(wrap(P[:,2]))>.3
    a=float(np.median(P[S,2]));c,s=math.cos(a),math.sin(a);M=np.array([[c,-s],[s,c]])
    ctr=P[S,:2].mean(0)
    Z=(P[S,:2]-ctr)@M
    G=np.rint(Z)
    assert np.max(abs(Z-G))<1e-8 and len(G)==25 and len(np.unique(G,axis=0))==25 and np.max(abs(G))==2
    inner=np.flatnonzero(S);ups=np.flatnonzero(~S)
    edges=sorted(contact(P,.011))
    C1={i:[] for i in ups}
    for y,z in edges:
        if S[y]!=S[z]:
            u,b=(z,y)if S[y]else(y,z);C1[u].append(b)
    near=np.array([i for i in ups if C1[i]],dtype=int)
    C2={i:[]for i in ups if i not in set(near)}
    for y,z in edges:
        if y in C2 and z in near:C2[y].append(z)
        if z in C2 and y in near:C2[z].append(y)
    outer=np.array([i for i in C2 if C2[i]],dtype=int)
    tracks=np.max(abs(G),axis=1)==2
    return inner,ups,near,outer,M,G,tracks,C1,C2

def vector_modes(u,v,kind):
    # u,v are lattice-cell normalized coordinates. In each mode opposite
    # edge or corner sectors bend at different bearings, not a rigid turn.
    w=np.maximum(abs(u),abs(v));amp=.31+.69*w
    if kind=='saddle':
        angle=amp*(.76*np.sign(u*v)+.25*(u-v)+.20*np.cos(math.pi*u))
        x=.55*u*v-.41*np.sin(math.pi*v)+.14*u*(1-v*v)
        y=-.52*u*v+.39*np.sin(math.pi*u)-.15*v*(1-u*u)
    elif kind=='stair':
        angle=amp*(.74*np.cos(math.pi*u)*np.cos(math.pi*v)+.32*(u+.3*v))
        x=.78*np.sin(math.pi*v)+.25*u*np.cos(math.pi*v)
        y=-.45*np.sin(math.pi*u)-.22*v*np.cos(math.pi*u)
    elif kind=='counterbend':
        angle=amp*(.78*np.sign(u)*np.cos(math.pi*v/2)+.55*v*np.cos(math.pi*u/2)+.32*u*v)
        x=.66*v*np.cos(math.pi*u/2)+.26*np.sin(math.pi*u)
        y=.47*u*np.cos(math.pi*v/2)-.40*np.sin(math.pi*v)
    else: raise ValueError(kind)
    return angle,np.c_[x,y]

def mode(P,T,kind,size):
    ii,uu,nn,oo,M,G,edge,M1,M2=T
    K,V=vector_modes(G[:,0]/2,G[:,1]/2,kind)
    # Taper the few interior labels, and remove bulk centre/angle translation
    # rather than making a hidden reorientation of the fixed core.
    W=np.where(edge,1.,.50)
    K=(K-np.mean(K))*W
    V=(V-V.mean(0))*W[:,None]
    d=np.zeros_like(P)
    d[ii,2]=size*K
    d[ii,:2]=size*V@M.T
    for a in nn:
        peers=M1[a];S=[]
        for i in peers:
            n=P[a,:2]-P[i,:2]
            # One exact old contact normal (for response only). No old face
            # is forced in the ensuing complete free native fit.
            k=int(np.argmax(abs(n)));axis=np.zeros(2);axis[k]=math.copysign(1.,n[k])
            t=P[i,2];q=t+d[i,2]
            ht=.5*(abs(math.cos(t))+abs(math.sin(t)))
            hq=.5*(abs(math.cos(q))+abs(math.sin(q)))
            slope=float(np.cross(np.r_[axis,0.],np.r_[n,0.])[2])
            R=np.r_[.74*d[i,:2]+(hq-ht)*axis,-.31*d[i,2]*math.copysign(1.,slope) if abs(slope)>1e-9 else -.26*d[i,2]]
            S.append(R)
        d[a]=np.mean(S,axis=0)
    for a in oo:d[a]=.36*np.mean(d[M2[a]],axis=0)
    d[:,:2]-=d[:,:2].mean(0)
    return d

def scramble(R,groups,rng):
    S=R.copy()
    for I in groups:
        if len(I)>1:S[I]=R[rng.permutation(I)]
    assert np.max(abs(np.sort(np.linalg.norm(S,axis=1))-np.sort(np.linalg.norm(R,axis=1))))<=1e-12
    return S

def measure(P):
    _,g=gaps(P);e=np.maximum(g,0.);B=[]
    for a in (0,1):
        H=strip(P,a,HIT).sum(axis=1);B.append(float(H.max()))
    return dict(sampled_true_chord_peaks=B,peak_pair_overlap=float(e.max(initial=0.)),sum_squared_sat_pair_overlap=float(e@e))

def test(P,T):
    core,up,n,o,M,W,edge,C1,C2=T
    z=mode(P,T,MODES[0],0.)
    assert np.max(abs(z))==0.
    assert len(set(core)&set(n))==0 and set(n).isdisjoint(set(o))
    assert np.max(abs(M.T@M-np.eye(2)))<1e-12
    # Analytic overlap gradient check native C with true sizes 1 and zero shear.
    rng=np.random.default_rng(SEED);q=P.copy()+rng.normal(0.,.04,P.shape);b=rng.normal(size=q.shape);b/=np.linalg.norm(b)
    f,g,_=shear.value(q,ONE,ZERO,REF)
    e=1e-7
    n=(shear.value(q+e*b,ONE,ZERO,REF)[0]-shear.value(q-e*b,ONE,ZERO,REF)[0])/(2*e)
    err=abs(float(np.sum(g*b))-n)
    assert err<1e-6
    half=strip(np.array([[0.,0.,np.pi/4]]),0,np.array([-0.6,0.,0.6]))
    assert np.allclose(half.ravel(),[np.sqrt(2)-1.2,np.sqrt(2),np.sqrt(2)-1.2],atol=2e-14)
    return dict(grad_directional_error=err,zero_amplitude_identity=True,true_diamond_chord_control=half.ravel().tolist())

def run(x):
    P,kind,s,idx=x
    T=find_contact(P)
    ii,uu,nn,oo,M,G,B,A,C=T
    R=mode(P,T,kind,s)
    rgen=np.random.default_rng(SEED+2313*idx)
    S=scramble(R,[ii[B],ii[~B],nn,oo],rgen)
    hist0=contact(P,TRACK)
    out=[]
    for key,D in zip(Arms,(R,S,np.zeros_like(R))):
        q=P+D;g=measure(q);E=contact(q,TRACK)
        changes=dict(core_edge_angles_gt_2deg=int((abs(D[ii[B],2])>math.radians(2.)).sum()),
            core_edge_angles_gt_4deg=int((abs(D[ii[B],2])>math.radians(4.)).sum()),
            outer_direct_angles_gt_05deg=int((abs(D[nn,2])>math.radians(.5)).sum()),
            outer_direct_center_gt_025=int((np.linalg.norm(D[nn,:2],axis=1)>.025).sum()),
            near_edges_lost=len(hist0-E),near_edges_added=len(E-hist0),
            center_RMS=float(np.sqrt(np.mean(np.sum(D[:,:2]**2,axis=1)))),
            angle_RMS_deg=float(np.rad2deg(np.sqrt(np.mean(D[:,2]**2)))))
        record=dict(arm=key,initial=changes,raw_geometry=g,trace=[])
        if g['peak_pair_overlap']>GP:
            record['stop']='raw peak overlap gate'
            out.append((record,[]));continue
        cand=[]
        for k,(w,m)in enumerate(zip(WALLS,CALLS)):
            q,t=stage(q,w,m)
            v=repair(q)
            if v is not None:
                width,Y,way=v
                t['repair_side']=width
                cand.append((width,Y,way,k,t['raw_peak']))
            record['trace'].append(t)
        out.append((record,cand))
    return kind,s,out

def material(P,Q,core,nn):
    A=contact(P,TRACK);B=contact(Q,TRACK)
    C=center(Q);b=C-P
    w=abs(wrap(Q[:,2]-P[:,2]))
    return dict(final_core_angles_gt_1deg=int((w[core]>math.radians(1.)).sum()),
        final_core_angles_gt_2deg=int((w[core]>math.radians(2.)).sum()),
        final_outward_neighbor_angles_gt_1deg=int((w[nn]>math.radians(1.)).sum()),
        final_outward_neighbor_centers_gt_025=int((np.linalg.norm(b[nn,:2],axis=1)>.025).sum()),
        moved_over_01_centers=int((np.linalg.norm(b[:,:2],axis=1)>.01).sum()),edges_lost=len(A-B),edges_added=len(B-A),
        chord_peaks=[peak(Q,a)['explicit_polygon_load']for a in (0,1)])

def main():
    a=ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("out",type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True);assert digest(z.baseline)==BASE
    for n,r in groups(z.baseline):
        if n==101:break
    else:raise ValueError('Missing n101')
    raw=r
    RT=routes(N,raw);assert all(t['side']for t in RT.values())
    P=center(np.asarray(raw,float));F=find_contact(P);core,nn=F[0],F[2]
    base_side=max(float(t['side'])for t in RT.values());assert abs(base_side-REF)<1e-12
    spec=dict(scope='explicitly warm S13 n101, no new n102 inputs',goal=N,strict_reference=base_side,material_gate=10.530533906,
        modes=MODES,initial_amplitudes=LEVELS,raw_pair_peak_gate=GP,walls=WALLS,max_native_calls=CALLS,
        genuine_nonrigid_request='at least four core boundary bearings and multiple affected outward neighbors',
        matched_arms=Arms,seed=SEED,core_labels=core.tolist(),outward_direct_labels=nn.tolist(),
        outward_second_labels=F[3].tolist(),max_workers=2)
    rec(D/'preregister.json',spec)
    shear.native(D)
    tests=test(P,F);Z=dict(spec=spec,S13_101_routes=RT,original_chord_peaks=[peak(P,a)for a in (0,1)],geometry_tests=tests,runs=[])
    tasks=[(P,k,L,i)for i,(k,L)in enumerate(itertools.product(MODES,LEVELS))]
    with ProcessPoolExecutor(max_workers=2)as pool:
        for i,(k,L,R)in enumerate(pool.map(run,tasks)):
            doc=dict(mode=k,amplitude=L,arms=[])
            for arm,cans in R:
                for W,Q,way,ix,raw_peak in sorted(cans,key=lambda t:t[0]):
                    x=exact(Q,W,D,f'{k}{i}_{arm["arm"]}')
                    if x['side'] is not None:
                        a=x['side']
                        arm['best']=dict(witness=x,legalizer=way,raw_peak=raw_peak,stage=ix,
                            beats_exact_S13=a<base_side,passes_material_gate=a<=10.530533906,**material(P,Q,core,nn))
                        break
                doc['arms'].append(arm)
            print(k,L,[(m['arm'],m.get('best',{}).get('witness',{}).get('side'),
                m.get('best',{}).get('final_core_angles_gt_1deg'))for m in doc['arms']],flush=True)
            Z['runs'].append(doc)
    W=[(q['best']['witness']['side'],r['mode'],r['amplitude'],q['arm'])for r in Z['runs']for q in r['arms']if q.get('best')]
    V={a:min((q for q in W if q[3]==a),default=None)for a in Arms}
    Z['summary']=dict(best=V,strict_success=any(m[0]<base_side for m in W),passes_material_gate=any(m[0]<=10.530533906 for m in W),verified_witnesses=len(W),
        stop_after_one_preregistered_portfolio=True)
    rec(D/'receipt.json',Z)
    print(Z['summary'],flush=True)
if __name__=='__main__':main()
