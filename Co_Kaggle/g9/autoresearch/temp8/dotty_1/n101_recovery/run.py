"""Sealed n102-only paired bearing-role exchange for 101 true unit squares."""
from argparse import ArgumentParser
import csv,hashlib,itertools,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from autoresearch.common.geometry import groups,bounds
from autoresearch.temp8.dotty_1.incumbent_pareto.geometry import strip
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact,wrap,gaps
from autoresearch.temp8.dotty_1.n92_collective.collective import center,contact,shear
from autoresearch.temp8.dotty_1.n92_lobes.topology_audit import peak
from autoresearch.temp8.dotty_1.n242_active.active import repair,data

N=101
SEED=82101191
DROPS=(23,44,100,77,95,45,5,65)
REF=10.535533905932770
ROOT=10.605828696431589
GATE=10.542563384982651
WALLS=(10.600,10.578,GATE,10.53053390593277)
CALLS=(300,350,400,450)
FAM=.20
ONE=np.ones(N)
ZERO=np.zeros(N)
SPACING=np.linspace(-5.28,5.28,141)+1.45e-7
PERM=np.array(list(itertools.permutations(range(4))),dtype=int)
ORDER1=np.arange(4)
FIXTURE='eab7e56c12d7644f985aaa004bb893cf02473f08256f1ee0589862be1423a33c'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def vals(q,W):return shear.value(q,ONE,ZERO,W)
def jsonout(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def nominate(P):
    a=abs(wrap(P[:,2]))>FAM;axis=~a
    mu=P[a,:2].mean(0);C=P[:,:2]-mu
    eig,v=np.linalg.eigh(C[a].T@C[a]);g=v[:,-1];g*=math.copysign(1.,g[0])
    x=C@g
    pair=sorted(contact(P,.040))
    K=np.zeros(len(P));near=[[]for _ in range(len(P))]
    for i,j in pair:
        if a[i]!=a[j]:
            near[i].append(j);near[j].append(i);K[i]+=1.;K[j]+=1.
    sv=np.zeros(len(P))
    for j in (0,1):
        H=strip(P,j,SPACING);over=np.maximum(H.sum(1)-GATE,0.)
        sv+=np.minimum(H,over[:,None]).sum(0)*(SPACING[1]-SPACING[0])
    R=[];diag=[]
    for s in (-1.,1.):
        c=s*x;th=float(np.quantile(c[a],.75))
        A=np.flatnonzero(a&(c>=th-1e-10))
        sc=2.2*(K[A]>0)+.33*K[A]+14.*sv[A]+.05*c[A]
        Z=A[np.argsort(-sc,kind='stable')[:3]]
        if len(Z)!=3:raise AssertionError('Need three true tilted-family candidates at each front')
        border=np.array(sorted({j for i in Z for j in near[i] if axis[j]}),dtype=int)
        if not len(border):
            border=np.flatnonzero(axis&(c>=th-.65))
        D=np.linalg.norm(P[Z,None,:2]-P[None,border,:2],axis=2).min(axis=0)
        sc=.42*K[border]+10.*sv[border]-.60*D+.024*c[border]
        z=int(border[np.argmax(sc)])
        R.append([*map(int,Z),z])
        diag.append(dict(projected_quartile=th,nominated_old_folded_angles_deg=np.rad2deg(wrap(P[R[-1],2])).tolist(),
             near_interface_degrees=K[R[-1]].astype(int).tolist(),chord_relief=sv[R[-1]].tolist(),
             material_projections=c[R[-1]].tolist()))
    A=np.array(R,dtype=int);assert len(np.unique(A))==8
    return A,g,diag

def bearing(P,J,g):
    Q=P.copy()
    # As agreed, six tilted labels go axis; two axis labels adopt the
    # actual corridor angle. Each arm gets identical orientation assignments.
    for j in J:
        Q[j[:3],2]=0.
        Q[j[3],2]=float(np.median(wrap(P[j[:3],2])))
    return Q

def templates(P,Q,J,g):
    d=np.zeros((len(P),2));i,j,U,_,S=data(Q,1.52)
    v=S.argmax(1);m=np.arange(len(i));h=np.maximum(-S[m,v]+.007,0.)
    A=U[m,v]*(h[:,None])
    for k in (0,1):
        d[:,k]=np.bincount(j,weights=A[:,k],minlength=len(P))-np.bincount(i,weights=A[:,k],minlength=len(P))
    t=Q[:,2];support=.5*(abs(np.cos(t))+abs(np.sin(t)))
    over=np.maximum(abs(Q[:,:2])+support[:,None]-GATE/2,0.)
    d-=.95*np.sign(Q[:,:2])*over
    D=[]
    for k,j in enumerate(J):
        old=P[j,:2];V=d[j].copy()
        # If a changed orientation makes a local pocket rather than a
        # collision, nominate gentle repacking into neighbor-made space.
        eps=np.linalg.norm(V,axis=1)<.037
        for a in np.flatnonzero(eps):
            z=old[(a+1)%4]-old[a]
            if np.linalg.norm(z)<1e-12:z=g.copy()
            V[a]=.087*z/np.linalg.norm(z)
        V-=.24*V.mean(0)
        A=np.linalg.norm(V,axis=1)
        V*=np.minimum(1.55,.37/np.maximum(A,1e-12))[:,None]
        assert np.isfinite(V).all() and np.sqrt(np.mean(np.sum(V*V,axis=1)))>.04
        D.append(V)
    return np.array(D)

def state(Q,J,U,K):
    T=Q.copy()
    for z in (0,1):T[J[z],:2]+=U[z,K[z]]
    return T

def table(Q,J,U):
    # Every proposed pose and chord here is a true unit square. Translation
    # permutes actual measured impulses among roles, never the angle bank.
    take=np.ones(len(Q),bool);take[J.ravel()]=False
    fixed=np.stack([strip(Q[take],a,SPACING).sum(1)for a in (0,1)],axis=0)
    front=[]
    for z in (0,1):
        Mp=[]
        for k in PERM:
            P=Q[J[z]].copy();P[:,:2]+=U[z,k]
            Mp.append(np.stack([strip(P,a,SPACING).sum(1)for a in (0,1)],axis=0))
        front.append(np.array(Mp))
    C=fixed[None,None,:,:]+front[0][:,None,:,:]+front[1][None,:,:,:]
    V=np.maximum(C-GATE,0.)
    return (V*V).sum(axis=(2,3))*(SPACING[1]-SPACING[0]),V.max(axis=(2,3))

def merit(T,J):
    # No native fitter calls in the discrete selection; exactly measure the
    # signed SAT residual and wall loss of the proposed true-unit seed.
    _,p=gaps(T);x=np.maximum(p,0.)
    t=T[:,2];h=.5*(abs(np.cos(t))+abs(np.sin(t)))
    B=np.maximum(abs(T[:,:2])+h[:,None]-WALLS[0]/2,0.)
    return float(x@x+np.sum(B*B)),float(max(x.max(initial=0.),B.max(initial=0.)))

def start(P,drop):
    J,V,diag=nominate(P);Q=bearing(P,J,V);U=templates(P,Q,J,V)
    T,H=table(Q,J,U)
    Z=[]
    # Interacting score over the same finite move bank for all arms.
    for u,v in itertools.product(range(len(PERM)),repeat=2):
        X=state(Q,J,U,(PERM[u],PERM[v]));r,p=merit(X,J)
        Z.append((T[u,v]+.30*r+.023*p,u,v,r,p))
    _,i,j,e,p=min(Z)
    r=np.random.default_rng(SEED+9923*drop)
    # Scramble correspondence of movement vectors within each front only.
    # This keeps both front-wise pointwise RMS multisets and invariant roles.
    der=PERM[np.all(PERM!=ORDER1,axis=1)]
    ia=PERM[i,der[r.integers(len(der))]];ja=PERM[j,der[r.integers(len(der))]]
    su=int(np.flatnonzero(np.all(PERM==ia,axis=1))[0]);sv=int(np.flatnonzero(np.all(PERM==ja,axis=1))[0])
    X=state(Q,J,U,(PERM[i],PERM[j]));Y=state(Q,J,U,(ia,ja))
    A=[]
    for label,Z,u,v in [('coupled',X,i,j),('scrambled',Y,su,sv)]:
        e,p=merit(Z,J);D=np.linalg.norm(Z[:,:2]-P[:,:2],axis=1)
        A.append((label,Z,dict(partner_permutations=[PERM[u].tolist(),PERM[v].tolist()],
            sampled_chord_square_overload=float(T[u,v]),sampled_chord_peak_overage=float(H[u,v]),
            true_sat_and_wall_energy=e,true_sat_and_wall_peak=p,
            per_front_movement_lengths=[sorted(D[j].tolist())for j in J],
            active_pose_center_RMS=float(np.sqrt(np.mean(D[J]**2))))))
    assert np.isclose(A[0][2]['active_pose_center_RMS'],A[1][2]['active_pose_center_RMS'],atol=1e-13)
    for a,b in zip(A[0][2]['per_front_movement_lengths'],A[1][2]['per_front_movement_lengths']):
        assert np.allclose(a,b,atol=1e-13)
    return J,diag,A

class Budget(Exception):pass
def stage(X,W,cap):
    cnt=0;best=None
    def f(z):
        nonlocal cnt,best
        if cnt>=cap:raise Budget
        cnt+=1;p=z.reshape((-1,3));v,g,top=vals(p,W)
        if best is None or v<best[0]:best=(v,p.copy(),top)
        return v,g.ravel()
    code='budget'
    try:
        # best accepted evaluation saved even if the hard cap interrupts
        # a line search; exact verification remains a separate requirement.
        a=minimize(f,X.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=cap,maxfun=cap,ftol=1e-18,gtol=4e-10,maxls=38))
        code=str(a.status)
    except Budget:pass
    e,q,h=best
    return q,dict(max_evaluations=cap,evaluations=cnt,wall_side=W,raw_energy=e,raw_peak=h,stop_status=code)

def physical(OUT,X,drop,j,tag,ref,J,orig):
    a=repair(X)
    if a is None:return None
    W,P,met=a
    orig_angles=abs(wrap(orig[:,2]))>FAM
    angles=abs(wrap(P[:,2]))>FAM
    E=contact(P,.04);A=contact(orig,.04)
    temp=dict(stage=j,legalizer=met,number_changed_roles=int(np.count_nonzero(angles[J]!=orig_angles[J])),
        new_near_edges=len(E-A),lost_near_edges=len(A-E),float_repair_side=W)
    return temp,P,W

def one(arguments):
    drop,R=arguments
    P=center(np.asarray(R[:drop]+R[drop+1:],float));J,diag,arms=start(P,drop)
    res=[]
    for name,q,d in arms:
        trace=[];E=[]
        for k,(w,m)in enumerate(zip(WALLS,CALLS)):
            q,t=stage(q,w,m)
            E.append(physical(None,q,drop,k,name,REF,J,P))
            trace.append(t)
        assert sum(t['evaluations']for t in trace)<=1500
        res.append((dict(arm=name,initial=d,stage_trace=trace),[z for z in E if z is not None]))
    return drop,J,diag,P,res

def main():
    a=ArgumentParser(description=__doc__);a.add_argument('fixture',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    assert sha(z.fixture)==FIXTURE
    records=list(groups(z.fixture));assert len(records)==1 and records[0][0]==102
    R=records[0][1]
    incoming=routes(102,R);assert all(r['side']for r in incoming.values())
    cfg=dict(fixture_sha256=FIXTURE,scored_n=101,reference_side=REF,legal_deletion_side=ROOT,required_recovery_side=GATE,
        ratio_gate=.90,physical_treatment_delta=.001,required_number_matched_wins=2,nominated_roles_required=4,near_contact_delta_required=8,
        source='n102-only CSV, no reference pose information read by this executable',cases=DROPS,max_native_evaluations=CALLS,walls=WALLS,
        finite_permuted_proposals_per_matched_pair=576,seed=SEED,stop_early_after_failed_preregistered_gate=True)
    jsonout(D/'preregister.json',cfg)
    shear.native(D)
    big=dict(spec=cfg,fixture_routes=incoming,runs=[])
    with ProcessPoolExecutor(max_workers=2)as pool:
        for i,(drop,J,diag,P,A) in enumerate(pool.map(one,[(d,R)for d in DROPS])):
            r=R[:drop]+R[drop+1:];start=routes(N,r)
            assert all(t['side']for t in start.values())
            initial=max(float(t['side'])for t in start.values());assert abs(initial-ROOT)<1e-12
            K=np.where(J>=drop,J+1,J)
            info=dict(drop=drop,verified_start_side=initial,source_roles=K.tolist(),role_diagnostic=diag,arms=[])
            for arm,cans in A:
                xp=None
                # Check fitted endpoints from low to high side, selecting first
                # four-route pass. Preserve genuine fitted results, independent
                # of the better legal no-fit deletion source if any.
                for meta,p,W in sorted(cans,key=lambda t:t[2]):
                    result=exact(p,W,D,f'drop{drop}_{arm["arm"]}')
                    if result['side'] is not None:
                        a=result['side'];good=a<=GATE
                        xp=dict(**meta,witness=result,recovered_fraction=(initial-a)/(initial-REF),clears_calibration=good,
                           strict_improvement=a<REF,meaningful_checkpoint=a<=REF-.005,
                           material_goal=a<=REF-.010,
                           survives_mechanism=meta['number_changed_roles']>=4 and meta['new_near_edges']+meta['lost_near_edges']>=8,
                           explicit_chord_peaks=[peak(p,t)['explicit_polygon_load']for t in (0,1)])
                        break
                arm['best']=xp
                info['arms'].append(arm)
            aa,bb=[v['best']for v in info['arms']]
            diff=None if aa is None or bb is None else bb['witness']['side']-aa['witness']['side']
            info['coupled_advantage']=diff
            print(drop,[(v['arm'],None if v['best'] is None else
                (v['best']['witness']['side'],v['best']['number_changed_roles'],v['best']['explicit_chord_peaks']))for v in info['arms']],diff,flush=True)
            big['runs'].append(info)
    good=sum(bool(r['arms'][0]['best'] and r['arms'][0]['best']['clears_calibration'])for r in big['runs'])
    wins=sum(r['coupled_advantage'] is not None and r['coupled_advantage']>.001 for r in big['runs'])
    fits=[(s['best']['witness']['side'],r['drop'],s['arm'])for r in big['runs']for s in r['arms']if s['best']]
    best=min(fits)if fits else None
    big['summary']=dict(recovery_treatments=good,matched_treatment_wins_over_001=wins,
        operational_gate_pass=bool(good>=1 and wins>=2),real_witness_below_S13=bool(best and best[0]<REF),best=best,
        n_exact_four_route_witnesses=len(fits))
    jsonout(D/'receipt.json',big)
    print(big['summary'],flush=True)
if __name__=='__main__':main()
