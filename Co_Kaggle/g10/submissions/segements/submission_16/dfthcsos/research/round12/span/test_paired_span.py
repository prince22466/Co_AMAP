"""Small synthetic oracles for the group-aware marginal and PSD transaction."""
import numpy as np
from quantized_pursuit import PairBasis
from paired_span import pairing, refit, separated_cross

p=PairBasis(6); rng=np.random.default_rng(411)
b,n=3,7
u=rng.normal(size=(2*b*n,p.n));u/=np.linalg.norm(u,axis=1,keepdims=True)
f=p.feature(u); Y=rng.normal(size=(f.shape[1],5)); K=Y@Y.T
q=np.empty((f.shape[1],0)); qgroup=[]; picked=np.full(2*b,-1,int)
available=np.ones(len(u),dtype=bool)
groups=np.arange(len(u))//(b*n)
for _ in range(2*b):
    rem=f-(f@q)@q.T
    v=rem/np.linalg.norm(rem,axis=1).clip(1e-8)[:,None]
    cross=np.square(v@K@q)
    val=np.einsum("ui,ij,uj->u",v,K,v)**2+2*(cross*(groups[:,None]==qgroup)).sum(axis=1)
    k=int(np.argmax(np.where(available,val,-np.inf))); j=k//n
    picked[j]=k; available[j*n:(j+1)*n]=False
    q=np.column_stack((q,v[k])); qgroup.append(groups[k])
np.testing.assert_equal(separated_cross(u,f@Y,b,n),picked)
assert pairing(np.array([[[1.,0.,0.]],[[0.,1.,0.]],[[1.,0.,0.]]]))==[([0,2],1.),([1],None)]
err,w,x,start=refit(np.diag([5.,4.,3.]),[np.eye(3)[:1],np.eye(3)[1:2]],np.zeros((2,1,3)),1,2)
assert np.isclose(err,3.) and np.isclose(start,np.sqrt(50))
np.testing.assert_allclose(x[0].T@x[0]+x[1].T@x[1],np.diag([5.,4.,0.]))
print("PASS: group-aware marginal matches explicit packed PSD oracle")
print("PASS: deterministic pairing and two-group refit recover a diagonal oracle")
