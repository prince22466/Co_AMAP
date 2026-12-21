"""Small shape oracles for the FeMoCo rectangle search."""
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import PairBasis
from rectangles import change_loss,make_controls,objective_geometry,propose
from prefix_dfs import anf_coefficients


def gf2(a):
    rows=np.asarray(a,dtype=np.uint8).copy()
    i=0
    for j in range(rows.shape[1]):
        k=np.flatnonzero(rows[i:,j])
        if not len(k):continue
        k=k[0]+i
        rows[[i,k]]=rows[[k,i]]
        rows[(np.arange(len(rows))!=i)&(rows[:,j]!=0)]^=rows[i]
        i+=1
        if i==len(rows):break
    return i


def main():
    np.random.seed(507)
    r,b,c=4,31,3
    n=6
    edges=np.asarray([(0,1),(0,2),(1,3),(1,4),(2,5)])
    pair=PairBasis(n)
    a=np.random.randint(0,64,(n+r*b,n-1),dtype=np.int64)
    w=np.random.randn(r,b,c)*.1
    t=np.random.randn(len(pair.i),len(pair.i))
    t=t@t.T
    f,x,E,xe,gr,cu=objective_geometry(a,w,t,pair,edges,n)
    for k in range(10):
        move=(k%(n-1),k%3,np.unique(np.random.randint(n,len(a),10)),0,0)
        expect=change_loss(a,move,w,f,x,E,xe,pair,edges,n)
        col,bit,rows,*_=move
        alter=a.copy(); alter[rows,col]^=1<<bit
        _,_,z,*_=objective_geometry(alter,w,t,pair,edges,n)
        np.testing.assert_allclose(expect,np.vdot(z,z)-np.vdot(E,E),atol=2e-10)
    # Pad the model to the complete 10-bit selection address space. A
    # Cartesian word wave touches at most the two adjacent batch deltas.
    a=np.random.randint(0,64,(696,75),dtype=np.int64)
    hi=[1,4,8]; lo=[17,22,33]
    ix=(64*np.asarray(hi)[:,None]+lo).ravel()
    b=a.copy(); b[ix,19]^=2
    delta=batch_deltas(b,8)^batch_deltas(a,8)
    assert np.flatnonzero(np.any(delta!=0,axis=(1,2))).tolist()==[2,3]
    for k in (2,3):
        for l,cap in ((6,1),(5,2)):
            rows=np.pad((delta[k,:,3]>>1)&1,(0,1024-len(a)))
            bits=anf_coefficients(rows[:,None].astype(np.uint8))
            assert gf2(bits.reshape(-1,1<<l)[1:,1:])==cap
    assert np.array_equal(a[:76],b[:76])
    ctl=make_controls(696,76)
    g=np.random.randn(*a.shape); curv=np.ones_like(g)
    found=propose(a,g,curv,ctl,76,15,"rectangle")
    assert len(found)==15
    for _,_,rows,h,l in found:
        assert len(rows)==h*l and h>=2 and l>=2
        assert rows.min()>=76 and rows.max()<len(a)
    print("PASS: 10 exact quartic loss changes, two-delta ANF rank, matching Cartesian proposals")

if __name__=="__main__":
    main()
