"""Small independent exhaustive check of the weighted dual-frame certificate."""
import itertools
import numpy as np
from scipy.linalg import qr, solve_triangular, eigvalsh
from row_screen import span

def test_all_subsets():
    rng=np.random.default_rng(413231)
    R,B,d,n=2,5,16,2
    P=rng.normal(size=(R*B,d))
    X=rng.normal(size=(5,d))
    T=X.T@X
    q,r,M,full=span(P,T)
    D=solve_triangular(r,np.eye(len(r)))
    D/=np.linalg.norm(D,axis=1)[:,None]
    energy=np.sum((D@M)**2,axis=1)
    gram=D@D.T
    z=np.sum(gram**2,axis=1)**-.75
    eng=(energy*z).reshape(R,B)
    cutoff=np.partition(eng,n-1,axis=1)[:,n-1]
    clipped=np.minimum(eng,cutoff[:,None]).ravel()/energy
    lam=eigvalsh(gram*np.sqrt(clipped[:,None]*clipped),check_finite=False)[-1]
    bound=full**2+np.sum(np.sort((clipped*energy/lam).reshape(R,B),axis=1)[:,:n])
    num=0
    for ds in itertools.product(itertools.combinations(range(B),n),repeat=R):
        drop=np.concatenate([np.array(row)+i*B for i,row in enumerate(ds)])
        _,_,_,err=span(np.delete(P,drop,axis=0),T)
        # Compare actual loss to both individual-subset and worst-balanced guarantees.
        assert err**2>=full**2+(clipped*energy)[drop].sum()/lam-1e-8
        assert err**2>=bound-1e-8
        num+=1
    assert num==100
if __name__=='__main__':
    test_all_subsets()
    print('PASS: all 100 balanced subsets')
