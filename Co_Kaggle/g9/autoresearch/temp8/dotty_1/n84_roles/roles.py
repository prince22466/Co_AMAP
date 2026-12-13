"""Warm n84, irreversibly change selected upright bearing roles before any free polish."""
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
from autoresearch.temp8.dotty_1.n92_hard_relay.relay import scout,strips
from autoresearch.temp8.dotty_1.n242_active.active import BASE,repair

N=84
TARGET=9.692934799014920
LIMIT=9.697934799014926
ROLES=((41,),(67,),(41,67))
CONVS=(.22,.72)
PRE_W=(9.725,9.705,9.698,TARGET)
PRE_BUD=(320,400,490,580)
FREEW=(TARGET,TARGET-.004,TARGET-.008)
FREEB=(470,570,675)
GEOM_G=.006
WALL_G=.002
CHORD_G=.003
ONE=np.ones(N)
ZERO=np.zeros(N)
VERT=np.array(list(itertools.product([-.5,.5],repeat=2)))

def hashf(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rec(f,o):f.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def geom(P,W):
    e,g=gaps(P);j=np.maximum(g,0.)
    h=.5*(abs(np.cos(P[:,2]))+abs(np.sin(P[:,2])))
    Z=np.maximum(abs(P[:,:2])+h[:,None]-W/2,0.)
    return dict(max_true_SAT_overlap=float(j.max(initial=0.)),max_wall_overlap=float(Z.max(initial=0.)),
        squared_overlap=float(j@j+np.sum(Z*Z)),overlapping_pairs=int((j>2e-8).sum()))
def wallsafe(P,W):
    V=P.copy();h=.5*(abs(np.cos(V[:,2]))+abs(np.sin(V[:,2])))
    r=W/2-h-4e-8
    V[:,:2]=np.clip(V[:,:2],-r[:,None],r[:,None])
    return V
def matrix(a):
    c,s=math.cos(a),math.sin(a)
    return np.array([[c,s],[-s,c]])
def rim(P):
    S=abs(wrap(P[:,2]))>.19
    E=contact(P,.065)
    adj=[[]for _ in range(N)]
    for i,j in E:adj[i].append(j);adj[j].append(i)
    hull=np.max(abs(P[:,:2]),axis=1)
    return S,adj,hull
def decoys(P):
    S,A,H=rim(P)
    picked={};used=set()
    for i in (41,67):
        assert not S[i] and sum(S[j]for j in A[i])>=1
        k=int(np.argmax(abs(P[i,:2])));s=np.sign(P[i,k]);target=P[i,1-k]
        C=[j for j in np.flatnonzero(~S)if j not in used
           and all(not S[u]for u in A[j])and s*P[j,k]>=H[i]-.10 and abs(P[j,1-k]-target)>1.24
           and abs(P[j,1-k])<4.2]
        j=min(C,key=lambda j:(abs(len(A[j])-len(A[i]))*.45+abs(abs(P[j,1-k])-abs(target))*.35,
            abs(P[j,1-k]-target),j))
        picked[i]=int(j);used.add(j)
    return picked
def prepared(P,ids):
    # Finite full-shape rotation around an old corner or center; no pose fit.
    Q=[]
    old=P.copy()
    for signs in itertools.product([-1,1],repeat=len(ids)):
        for V in itertools.product(range(5),repeat=len(ids)):
            p=old.copy()
            for i,sg,h in zip(ids,signs,V):
                theta=sg*.255
                if h<4:p[i,:2]+=VERT[h]@matrix(p[i,2])-VERT[h]@matrix(theta)
                p[i,2]=theta
            p=wallsafe(p,PRE_W[0]);y=geom(p,PRE_W[0])
            Q.append((y['squared_overlap']+.07*y['max_true_SAT_overlap'],signs,V,p,y))
    _,s,v,p,g=min(Q,key=lambda q:(q[0],q[1],q[2]))
    return p,s,v,g
def matched(P,ids,s,V):
    p=P.copy()
    for i,sg,h in zip(ids,s,V):
        theta=sg*.255
        if h<4:p[i,:2]+=VERT[h]@matrix(p[i,2])-VERT[h]@matrix(theta)
        p[i,2]=theta
    return wallsafe(p,PRE_W[0])
def guards(P,ids,sg,k,free,zero):
    z=wrap(P[:,2]);t=abs(z)>.19
    R=np.linalg.norm(P[:,None,:2]-P[np.asarray(ids,dtype=int),:2],axis=2).min(1) if ids else np.full(N,np.inf)
    dv=np.where(R<1.6,(.155,.187,.219,.248)[k],np.where(R<2.8,(.103,.126,.155,.188)[k],(.040,.055,.070,.084)[k]))
    if zero:dv[:]=(.040,.055,.070,.084)[k]
    low=P.copy();hi=P.copy()
    if free:low[:,:2]=-6.;hi[:,:2]=6.
    else:low[:,:2]-=dv[:,None];hi[:,:2]+=dv[:,None]
    low[:,2]=np.where(t,z-.103,-.015);hi[:,2]=np.where(t,z+.103,.015)
    if free and not zero:
        low[:,2]=-np.pi*.90;hi[:,2]=np.pi*.90
    if free and zero:
        low[:,2]=np.where(t,.19,-.015);hi[:,2]=np.where(t,.76,.015)
    for i,s in zip(ids,sg):
        lo,hh=CONVS
        low[i,2],hi[i,2]= (lo,hh)if s==1 else (-hh,-lo)
    return list(zip(low.ravel(),hi.ravel()))
def chord_objective(P,L,probes,w):
    E,D,p=shear.value(P,ONE,ZERO,L)
    half=probes[1]
    if w:
        for i,Y in enumerate(probes[0]):
            q,x,a=strips(P,i,Y,half);u=np.maximum(q-L-.0004,0.)
            E+=w*(u@u)
            D[:,i]+=2.*w*(u@x)
            D[:,2]+=2.*w*(u@a)
    return E,D,p
class Budget(Exception):pass
def stage(X,W,cap,range0,w):
    cnt=0;best=None;probes=scout(X,W,half=.018,k=7)
    def f(t):
        nonlocal cnt,best
        if cnt>=cap:raise Budget
        cnt+=1;p=t.reshape((-1,3));v,g,top=chord_objective(p,W,probes,w)
        if best is None or v<best[0]:best=v,p.copy(),top
        return v,g.ravel()
    code='budget'
    try:
        sol=minimize(f,X.ravel(),method='L-BFGS-B',jac=True,bounds=range0,
            options=dict(maxiter=cap,maxfun=cap,ftol=1e-18,gtol=4e-10,maxls=38))
        code=str(sol.status)
    except Budget:pass
    e,q,h=best
    return q,dict(wall=W,evaluations=cnt,max_evaluations=cap,native_peak=h,result=code,chord_weight=w)
def unchanged_roles(P,Q,ids):
    t=abs(wrap(P[:,2]))>.19;z=abs(wrap(Q[:,2]))
    assigned=[float(z[i])for i in ids]
    return dict(assigned_folded_rad=assigned,assigned_roles_preserved=all(x>=CONVS[0]-1e-10 for x in assigned),
      total_tilted_above_threshold=int((z>.19).sum()),old_uprights_above_threshold=int((z[~t]>.19).sum()),
      old_tilted_now_upright=int((z[t]<=.19).sum()))
def runner(job):
    ix,arm,P,Q,ids,sg=job
    x=Q.copy();A=[];R=[]
    for k,(w,m)in enumerate(zip(PRE_W,PRE_BUD)):
        u=guards(P,ids,sg,k,False,arm=='untouched')
        x,d=stage(x,w,m,u,(.22,.33,.41,.42)[k])
        g=geom(x,w);d.update(g)
        a=repair(x)
        if a is not None:
            v,y,j=a;d['repair_width']=v;A.append((v,y,j,'guarded',k))
        R.append(d)
    f=geom(x,TARGET);f['true_polygon_chord_peaks']=[peak(x,a)['explicit_polygon_load']for a in (0,1)]
    f.update(unchanged_roles(P,x,ids))
    g=(f['max_true_SAT_overlap']<=GEOM_G and f['max_wall_overlap']<=WALL_G and
       max(f['true_polygon_chord_peaks'])<=TARGET+CHORD_G and
       f['assigned_roles_preserved'] and (not ids or f['total_tilted_above_threshold']>=38))
    v=dict(arm=arm,case=ix,ids=ids,signs=sg,guarded_trace=R,guarded_final=f,passes_full_physical_gate=g)
    return v,x,A
def polish(j):
    P,report,x=j
    ids=report['ids'];sg=report['signs']
    outcomes=[];updates=[]
    for k,(W,m)in enumerate(zip(FREEW,FREEB)):
        b=guards(P,ids,sg,0,True,report['arm']=='untouched')
        x,d=stage(x,W,m,b,(.10,.09,0.)[k]);r=repair(x)
        if r is not None:
            L,Q,met=r;outcomes.append((L,Q,met,'released_except_role',k));d['repair_width']=L
        updates.append(d)
    return updates,outcomes
def main():
    a=ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("out",type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    assert hashf(z.baseline)==BASE
    raw=next(r for n,r in groups(z.baseline)if n==N)
    old=routes(N,raw);assert all(t['side']for t in old.values())
    inc=max(float(x['side'])for x in old.values());assert abs(inc-LIMIT)<1e-12
    P=center(np.asarray(raw,float));H=decoys(P);bank,A=rim(P)[:2]
    prelim=[]
    spec=dict(scope='warm owned n84, permanent role bounds in every fit except unchanged control, no n83 data',
       baseline_sha=BASE,original_upright=47,original_tilted=37,actual_proposed_cores=ROLES,
       chosen_matches=H,matched='decoy receives same pivot and sign and same bounds on similar pure-axis wall label; untouched arm preserves all original bearing roles',
       role_angle_rad=CONVS,offered_side_strict_below=inc,material_gate=TARGET,
       max_pair_overlapped_before_release=GEOM_G,max_wall_before_release=WALL_G,
       max_full_polygon_chord_width_before_release=TARGET+CHORD_G,guarded_walls=PRE_W,guarded_budgets=PRE_BUD,
       full_release_walls=FREEW,full_release_budgets=FREEB,never_release_nominated_new_role_bound=True,
       release_policy='at least one treatment must pass all physical gates, then only individual passing arms may receive unrestricted moves subject to hard roles')
    rec(D/'preregister.json',spec)
    shear.native(D)
    for i,J in enumerate(ROLES):
        A,sg,V,g=prepared(P,J)
        K=tuple(H[j]for j in J);B=matched(P,K,sg,V)
        ctxt=dict(case=i,assigned=J,decoy=K,chosen_corner_pivots=V,sign=sg,input_rotated_g=g,input_decoy_geom=geom(B,PRE_W[0]),
                  mixed_source_contacts={j:[int(k)for k in rim(P)[1][j]if bank[k]]for j in J})
        prelim.append((ctxt,[(i,'treatment',P,A,J,sg),(i,'decoy',P,B,K,sg),
                            (i,'untouched',P,wallsafe(P,PRE_W[0]),(),())]))
    with ProcessPoolExecutor(max_workers=2)as pool:R=list(pool.map(runner,[j for c,a in prelim for j in a]))
    do_any=any(r['arm']=='treatment'and r['passes_full_physical_gate'] for r,_,_ in R)
    outfile=dict(spec=spec,source_exact_routes=old,source_polygon_chords=[peak(P,a)for a in (0,1)],
        inputs=[c for c,a in prelim],fit_release_started=do_any,runs=[])
    for r,x,k in R:
        if do_any and r['passes_full_physical_gate']:
            T,W=polish((P,r,x));r['released_trace']=T;k+=W
        h=r['guarded_final'];i=r['case'];a=r['arm']
        for L,Q,m,s,q in sorted(k,key=lambda q:q[0]):
            v=exact(Q,L,D,f'case{i}_{a}')
            if v['side'] is None:continue
            R0=unchanged_roles(P,Q,r['ids'])
            assert R0['assigned_roles_preserved']
            r.update(witness=v,legalization=m,best_stage_type=s,best_stage=q,
                best_exact_bearing_roles=R0,final_true_chord_peaks=[peak(Q,j)['explicit_polygon_load']for j in (0,1)],
                new_strict_gain=v['side']<inc,material_gain=v['side']<=TARGET)
            break
        print(i,a,h['max_true_SAT_overlap'],h['max_wall_overlap'],h['true_polygon_chord_peaks'],h['total_tilted_above_threshold'],
            r['passes_full_physical_gate'],r.get('witness',{}).get('side'),flush=True)
        outfile['runs'].append(r)
    outfile['strict_offers']=sum(bool(r.get('new_strict_gain'))for r in outfile['runs'])
    rec(D/'receipt.json',outfile)
if __name__=='__main__':main()
