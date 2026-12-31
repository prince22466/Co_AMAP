import numpy as np
from lp_thermal import native_model,rom_model,solve,q_from_flow
rng=np.random.default_rng(42);n=4;H=6;x=np.full(n,296.5);F=x+.25;g=np.full(n,.4);m=np.full(n,.85);q=rng.uniform(0.,1.,(H,n));z,A=native_model(x,F,g,m,H);pred=z+(A@q.ravel()).reshape(H,n);f=F.copy();y=x.copy();actual=[]
for j in range(H):
 t=f-g*q[j];actual.append(t);f=f+m*(t-y);y=t
assert np.allclose(pred,actual,atol=1e-12)
B=np.eye(n)*.4;slow=np.stack([np.eye(n)*.15,np.eye(n)*.1]);alpha=np.array([.5,.1]);E=rng.normal(size=(2,n));H0=x+.5;drift=np.full(n,.02);z,A=rom_model(x,H0,drift,E,B,slow,alpha,H);pred=z+(A@q.ravel()).reshape(H,n);actual=[]
for j in range(H):
 actual.append(H0+j*drift+np.einsum('kij,kj->i',slow,E)-B@q[j]);E=E*(1-alpha[:,None])-alpha[:,None]*q[j]
assert np.allclose(pred,actual,atol=1e-12)
z,A=native_model(x,F,g,m,H);pat=np.ones(H,bool);s=np.full(H,285.);r=np.full(H,.7);pk=np.ones(H);area=np.ones(n)/n;w=np.ones(H);u=np.full((H,n),297.);l=np.full((H,n),294.)
a=solve(z,A,pat,s,r,pk,area,305.,x,w,.2,3.,4.,.23,.1,u,l);assert a and a['valid'];print('always_on',a['cost'],a['temperature'][-1])
for pat in [np.array([1,0,1,1,1,1],bool),np.array([0,1,1,1,1,1],bool)]:
 a=solve(z,A,pat,s,r,pk,area,305.,x,w,.2,3.,4.,.23,.1,u,l);assert a and a['valid'] and not np.any(a['air'][~pat]);print('planned_coast',pat.tolist(),a['cost'],a['temperature'][-1])
q,t=q_from_flow(F,np.diag(g),np.full(n,.1),285.);assert np.allclose(t,F-g*q);assert np.allclose(q,.1*(t-285.));print('native/ROM linear model, duty and actuator constraints PASS')
