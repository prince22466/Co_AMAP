"""One exact-mouth nonrigid handoff experiment from the owned S13 n83 donor."""
from argparse import ArgumentParser
import itertools,json,hashlib,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact,wrap,gaps
from autoresearch.temp8.dotty_1.n92_collective.collective import center,contact,shear
from autoresearch.temp8.dotty_1.n92_lobes.topology_audit import peak
from autoresearch.temp8.dotty_1.n242_active.active import BASE,repair,data
N=84
TARGET=9.69293479901492
GATE_PEAK=.20
GATE_ENERGY=.130
SEED=83184286
FIXSEP=1.30
PULSES=(.085,.115,.145,.176)
BENDS=(.09,.145,.205)
G=(.53,.32)
WALLS=(9.760,9.729,9.709,9.697934799014926, TARGET,9.689, TARGET)
CALLS=(200,230,260,300,330,375,410)
ONE=np.ones(N)
ZERO=np.zeros(N)
PROPOSAL_CAP=2
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rec(f,d):f.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def clip(P,W=TARGET):
    q=P.copy();h=.5*(abs(np.cos(q[:,2]))+abs(np.sin(q[:,2])))
    M=W/2-h-4e-8
    q[:,:2]=np.clip(q[:,:2],-M[:,None],M[:,None]);return q
def metric(P,W=TARGET):
    e,g=gaps(P);v=np.maximum(g,0.)
    h=.5*(abs(np.cos(P[:,2]))+abs(np.sin(P[:,2])))
    x=np.maximum(abs(P[:,:2])+h[:,None]-W/2,0.)
    return dict(True_peak_pair=float(v.max(initial=0.)),True_wall_peak=float(x.max(initial=0.)),
        True_energy=float(v@v+np.sum(x*x)),pair_count=int(np.count_nonzero(v>2e-8)))
def wallmouth(P):
    S=shear.find(P,TARGET,5,span=FIXSEP);A=[]
    for apert,q in S:
        Q=clip(np.r_[P,q[None,:]])
        a=metric(Q)
        A.append((a['True_peak_pair']+.07*a['True_energy'],float(apert),Q[-1],a,q))
    A.sort(key=lambda t:(t[0],-t[1],t[2][0],t[2][1]))
    return A[0],A
def pressures(P,new):
    H=np.r_[P,new[None,:]]
    i,j,U,S,F=data(H,1.48)
    v=F.argmax(axis=1);k=np.arange(len(v));normal=U[k,v];crit=F[k,v]
    roots=np.flatnonzero((j==N-1)&(crit<-.02))
    info=[(int(i[q]),normal[q].copy(),float(-crit[q])) for q in roots]
    assert len(info)>1
    return info
def handoff(P,site,I,amp,bend):
    direct=np.zeros_like(P)
    for i,axis,d in I:
        direct[i,:2]=-axis*amp*(.58+.42*d/max(v[2]for v in I))
        t=wrap(P[i,2])
        if abs(t)>.20:direct[i,2]=-math.copysign(bend,t)
    Root=set(i for i,_,_ in I)
    A,B,_,_,V=data(P,1.48);vv=V.max(axis=1)
    # Finite pulse into connected old contacts, not an iterative fit.
    link=[(int(i),int(j),float(g))for i,j,g in zip(A,B,vv)if g<=.105]
    allowed=np.linalg.norm(P[:,:2]-site[:2],axis=1)<3.02
    D=direct.copy();seen=set(Root);old=Root.copy();pulse=np.zeros_like(P);waves=[]
    for k,W in enumerate(G):
        q=clip(P+D)
        i,j,U,S,F=data(q,1.62);v=F.argmax(axis=1);R={tuple(e):k for k,e in enumerate(zip(i,j))}
        normals=U[np.arange(len(i)),v]
        gaps0=F[np.arange(len(i)),v]
        feed={}
        for i,j,z in link:
            if i in old and j not in seen and allowed[j]:a,b,sign=i,j,1.
            elif j in old and i not in seen and allowed[i]:a,b,sign=j,i,-1.
            else:continue
            u=R.get((i,j),-1)
            if u<0:continue
            lost=max(0.,-.012-gaps0[u])
            if lost<=.006:continue
            d=np.zeros(3);d[:2]=sign*normals[u]*(W*min(lost,.20))
            if abs(wrap(P[b,2]))>.20:
                d[2]=-.72*math.copysign(min(.24,lost),wrap(P[b,2]))*(1. if k==0 else .7)
            feed.setdefault(b,[]).append(d)
        old=set(feed);seen|=old
        for j,L in feed.items():
            f=np.sum(L,axis=0);m=np.linalg.norm(f[:2])
            if m>.09:f[:2]*=.09/m
            D[j]=f;pulse[j]=f
        waves.append(sorted(old))
    return direct,pulse,waves
def decoy(P,site,D,I,seed):
    rng=np.random.default_rng(seed)
    q=D.copy();root={x[0]for x in I}
    t=abs(wrap(P[:,2]))>.20;r=np.linalg.norm(P[:,:2]-site[:2],axis=1)
    chosen=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12)
    taken=[];out={};X=np.zeros_like(D)
    for i in sorted(chosen,key=lambda j:-r[j]):
        ids=[int(j)for j in range(len(P))if j not in root and j not in taken and j!=i and t[i]==t[j]
             and abs(r[i]-r[j])<.85 and r[j]<3.50]
        if not ids:ids=[int(j)for j in range(len(P))if j not in root and j not in taken and t[i]==t[j]]
        if not ids:raise AssertionError('paired recipient shortage')
        j=min(ids,key=lambda j:abs(r[i]-r[j])+.44*rng.random()-(.34 if np.linalg.norm(D[j])<1e-12 else 0))
        X[j]=D[i];taken.append(j);out[int(i)]=j
    assert np.isclose(np.sum(D*D),np.sum(X*X),atol=1e-12)
    return X,out
def diagnose(P,site,Q):
    p=Q[:-1];a=center(p)-center(P)
    aa=abs(wrap(p[:,2]-P[:,2]));above=np.linalg.norm(a[:,:2],axis=1)
    E=contact(P,.033);B=contact(p,.033)
    return dict(**metric(Q),old_centers_moved_over_018=int(np.sum(above>.018)),
        old_angles_moved_over_3deg=int(np.sum(aa>math.radians(3.))),
        changed_old_contacts=len(E-B)+len(B-E),lost_old_contacts=len(E-B),added_old_contacts=len(B-E),
        max_old_displacement=float(above.max()), inlet_center=site.tolist())
def gate(d):
    return (d['True_peak_pair']<=GATE_PEAK and d['True_wall_peak']<=1.5e-8 and d['True_energy']<=GATE_ENERGY and
        d['old_centers_moved_over_018']>=5 and d['old_angles_moved_over_3deg']>=2 and d['changed_old_contacts']>=5)
def precursor(P,site):
    I=pressures(P,site);B=[];selection=[]
    for ix,(p,b)in enumerate(itertools.product(PULSES,BENDS)):
        d1,d2,L=handoff(P,site,I,p,b)
        X=clip(np.r_[P+d1+d2,site[None,:]])
        Y,M=decoy(P,site,d2,I,SEED+1349*ix)
        Q=clip(np.r_[P+d1+Y,site[None,:]])
        e=diagnose(P,site,X);c=diagnose(P,site,Q);g1,g2=gate(e),gate(c)
        r=dict(ix=ix,pulse=p,bend=b,wave_labels=L,roots=[u[0]for u in I],decoy_mapping=M,
               coupled=e,decoy=c,physical_coupled=g1,physical_decoy=g2,paired_fit_gate=g1 and g2)
        B.append(r)
        if g1 and g2 and M:selection.append((e['True_energy']+.05*e['True_peak_pair'],ix,X,Q,r))
    return I,B,sorted(selection,key=lambda x:(x[0],x[1]))[:PROPOSAL_CAP]
class Budget(Exception):pass
def stage(X,W,cap,guide,weight):
    count=0;best=None
    def f(t):
        nonlocal count,best
        if count>=cap:raise Budget
        count+=1
        p=t.reshape((-1,3));v,g,top=shear.value(p,ONE,ZERO,W)
        if weight:
            z=p-guide
            v+=weight*np.sum(z*z);g+=2.*weight*z
        if best is None or v<best[0]:best=v,p.copy(),top
        return v,g.ravel()
    code='budget'
    try:
        sol=minimize(f,X.ravel(),method='L-BFGS-B',jac=True,
            options=dict(maxiter=cap,maxfun=cap,ftol=1e-18,gtol=4e-10,maxls=38))
        code=str(sol.status)
    except Budget:pass
    e,q,h=best
    return q,dict(wall=W,evaluations=count,max_evaluations=cap,native_peak=h,result=code)
def runner(job):
    ix,arm,Q=job;x=Q.copy();A=[];R=[]
    for k,(w,m)in enumerate(zip(WALLS,CALLS)):
        x,d=stage(x,w,m,Q,(.018,.006,0.,0.,0.,0.,0.)[k])
        a=repair(x)
        if a is not None:
            v,y,j=a;d['repair_width']=v;A.append((v,y,j,k))
        R.append(d)
    return ix,arm,R,A
def main():
    a=ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("out",type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    assert sha(z.baseline)==BASE
    b={}
    for n,r in groups(z.baseline):
        if n>84:break
        if n>=83:b[n]=r
    ref={n:routes(n,r)for n,r in b.items()}
    for n in ref:assert all(t['side']for t in ref[n].values())
    inc=max(float(x['side'])for x in ref[84].values())
    assert TARGET<=inc-.00499999 and inc-TARGET<=.00500001
    P=center(np.asarray(b[83],float))
    spec=dict(N=N,baseline_sha=BASE,
       scope='n83 donor CSV only for physical input (n84 exact comparator scalar); complete entrant and two finite contact handoff waves, no smaller entrant or rigid grain transplant',
       source_count=83,incumbent_ctl=inc,W_target=TARGET,
       max_pair_penetration=GATE_PEAK,max_squared_overlap=GATE_ENERGY,wall_safe_precursor_required=True,
       measured_nonrigid_min_centers=5,measured_nonrigid_min_angles_over_3deg=2,measured_nonrigid_min_contacts=5,
       pulse_bank=PULSES,bend_bank=BENDS,one_best_enclosed_mouth_only=True,
       matched_decoy='same direct blocker shifts and same transmission-vector inventory, permuted nearby recipients in same bearing class',
       qualify_both_precursors=True,max_pairs=PROPOSAL_CAP,wall_continuation=WALLS,max_native_evaluations=CALLS,seed=SEED)
    rec(D/'preregister.json',spec)
    mouth,sites=wallmouth(P)
    site=mouth[2]
    ro,B,sel=precursor(P,site)
    S=dict(spec=spec,source_exact_routes=ref,screen_initial_sites=[dict(sampled_old_slot_side=s,raw_pose=q.tolist(),wall_safe_full_unit=p.tolist(),metric=m)for _,s,p,m,q in sites],
          selected_mouth=(site.tolist()),blocking_roots=[dict(label=u,normal=d.tolist(),initial_penetration=v)for u,d,v in ro],
          precursor_bank=B,fit_gate_pass=bool(sel),fit_count=len(sel),exact_fits=[])
    if not sel:
        rec(D/'receipt.json',S)
        print('NO FIT', site, [(x['ix'],x['coupled']['True_peak_pair'],x['decoy']['True_peak_pair'],x['coupled']['old_centers_moved_over_018'],x['coupled']['old_angles_moved_over_3deg'],x['physical_coupled'],x['physical_decoy'])for x in B],flush=True)
        return
    shear.native(D)
    jobs=[(i,a,z)for _,i,p,q,_ in sel for a,z in [('coupled',p),('decoy',q)]]
    with ProcessPoolExecutor(max_workers=2)as pool:
        for i,arm,t,C in pool.map(runner,jobs):
            v=dict(arm=arm,precursor_index=i,trace=t)
            for W,Y,met,k in sorted(C,key=lambda q:q[0]):
                F=exact(Y,W,D,f'case{i}_{arm}')
                if F['side'] is not None:
                    v.update(witness=F,method=met,stage=k,
                      actual_S13_improvement=F['side']<inc,strict_target=F['side']<=TARGET,
                      exact_polygon_chord_peaks=[peak(Y,a)['explicit_polygon_load']for a in (0,1)])
                    break
            print(i,arm,v.get('witness',{}).get('side'),flush=True)
            S['exact_fits'].append(v)
    S['conclusion']=dict(has_score_offer=any(r.get('actual_S13_improvement')for r in S['exact_fits']),
          passes_material_target=any(r.get('strict_target')for r in S['exact_fits']),strict_gate_open_completed=True)
    rec(D/'receipt.json',S)
if __name__=='__main__':main()
