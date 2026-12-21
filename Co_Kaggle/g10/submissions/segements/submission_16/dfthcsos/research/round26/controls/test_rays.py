"""Finite FeMoCo ray-update arithmetic against independently dense Grams."""
import numpy as np
from quantized_pursuit import PairBasis,quantize
from ray_steps import ranks,geodesic_proposals
x=np.random.default_rng(42)
n=8;b=4;c=3
u=x.normal(size=(b,n));u/=np.linalg.norm(u,axis=1)[:,None]
pair=PairBasis(n)
f=pair.feature(u); w=x.normal(size=(b,c)); z=w.T@f
teacher=x.normal(size=(6,len(pair.i)));t=teacher.T@teacher
E=t-z.T@z
edges=np.array([(0,1),(0,2),(1,3),(1,4),(2,5),(3,6),(4,7)])
for b1 in range(b):
    h=w[b1]@z;M=pair.unpack(E@h)
    for mode in ("gradient","spectral"):
        pts=geodesic_proposals(u[b1],M,(.016,.03,.067,.11),mode)
        _,uq=quantize(pts,edges,7); diff=pair.feature(uq)-f[b1]
        calc=ranks(diff,h,w[b1]@w[b1],E)
        for k,change in enumerate(calc):
            y=z+np.outer(w[b1],diff[k])
            check=np.sum((t-y.T@y)**2)-np.sum(E*E)
            np.testing.assert_allclose(check,change,rtol=1.e-10,atol=2.e-12)
print("PASS: exact local ray changes match independent dense Gram arithmetic")

from dual_lattice import real_chart
from lattice_adam import forward
rad=2*np.pi/128.
th=real_chart(u,edges,rad,np.zeros((len(u),n-1)),7)
np.testing.assert_allclose(forward(th*rad,edges,n)[0],u,rtol=0.,atol=2.e-15)
print("PASS: real-valued inverse rooted chart preserves physical rays")
