"""Passive rational Krylov reduction of public scenario thermal physics.
No occupant state used. Full finite-difference thermal matrix plus internal-mass
nodes; ignores intra-room stochastic mixing in perturbation dynamics. Exact
room heat impulse at lag zero, approximate later transfer; validate with replay.
"""
import os,sys,random,time,json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
root=Path(__file__).resolve().parent.parent;repo=root/'repo';data=repo/'Co_Kaggle/g8/competition_material/Data';r=root/'trajectory_search';os.chdir(data);sys.path[:0]=[str(data),str(repo)];from smart_buildings.evaluate import load_hybrid_environment
cfg=data/'smart_buildings/training_scenarios/building_train_8/singapore_7/config.gin';random.seed(184271);np.random.seed(184271);env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.;o,_=env.reset();sim=env.building.simulator;s=sim._solver;h=sim._weather_controller.get_air_convection_coefficient(sim.current_timestamp)
C=s._capacitance_rate;mask=s._mass_coupling>0;ids=np.flatnonzero(mask);Cm=s._mass_coupling[mask]/s._mass_gained[mask];Gm=s._mass_coupling[mask]/s._mass_retained[mask];K=s.matrix(h)-sp.diags(C+s._mass_coupling);K=K.tocsc();B=s._applied.toarray()*1000;S=s._sensed;nc=len(C);nm=len(Cm);sq=np.sqrt(np.clip(C,1e-18,None));sqm=np.sqrt(Cm);assert np.min(C)>0
print('nodes',nc,nm,'rank',B.shape[1],'min C',C.min(), 'K sym',(K-K.T).data.max(initial=0),flush=True);start=time.monotonic()
# Basis includes the exact discrete one-step input response (shift=1) and
# steady-ish/slow thermal directions at several decades. Keep all independent
# directions; QR normalizes in heat-capacity-weighted coordinates.
shifts=[1.,.4,.15,.06,.02,.007,.002,.0006,.00015];Q=np.zeros((nc+nm,0))
for shift in shifts:
 t=time.monotonic();effective=np.zeros(nc);effective[mask]=shift*Cm*Gm/(shift*Cm+Gm);A=K+sp.diags(shift*C+effective);lu=splu(A.tocsc());X=lu.solve(B);Y=Gm[:,None]/(shift*Cm[:,None]+Gm[:,None])*X[mask];v=np.vstack([X*sq[:,None],Y*sqm[:,None]]);del lu,A,X,Y
 norms=np.linalg.norm(v,axis=0);v/=norms
 for _ in range(2):v-=Q@(Q.T@v)
 q,rv=np.linalg.qr(v,mode='reduced');keep=np.abs(np.diag(rv))>1e-8;Q=np.hstack([Q,q[:,keep]]);print('shift',shift,'rank',Q.shape[1],'seconds',time.monotonic()-t,flush=True)
# Project continuous conductance; state has M-weighted units.
X=Q[:nc]/sq[:,None];Y=Q[nc:]/sqm[:,None];force=K@X;mm=Gm[:,None]*(X[mask]-Y);force[mask]+=mm;force/=sq[:,None];F=np.vstack([force,-mm/sqm[:,None]]);Kr=Q.T@F;Kr=(Kr+Kr.T)/2;evals,E=np.linalg.eigh(Kr);assert evals.min()>-1e-8;evals=np.maximum(evals,0.);decay=1/(1+evals);projB=(Q[:nc].T@(B/sq[:,None]));projC=S@X;Bm=decay[:,None]*(E.T@projB);Co=projC@E;G0=Co@Bm
exact=S@splu(s.matrix(h)).solve(B);err=np.max(np.abs(G0-exact));print('modal rank',len(decay),'decay',decay.min(),decay.max(),'exact G0 error',err,flush=True);assert err<1e-6
np.savez_compressed(r/'round2_phys_rom.npz',decay=decay,B=Bm,C=Co,G=G0,exact_G=exact,names=np.array(sim._coupled_vavs));res=dict(rank=len(decay),shift=shifts,exact_G0_error=float(err),min_decay=float(decay.min()),max_decay=float(decay.max()),seconds=time.monotonic()-start,nodes=nc+nm);(r/'round2_phys_rom_receipt.json').write_text(json.dumps(res,indent=2));print(json.dumps(res),flush=True)
