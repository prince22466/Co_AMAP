"""Known-answer channel split, sign-invariant assignment, and exact rank capture."""
import numpy as np
from migrate_width import compress,groups_for_drop,pursue
from quantized_pursuit import fit_block


def main():
    rng=np.random.default_rng(692713)
    F=rng.normal(size=(10,21))
    w=rng.normal(size=(10,6));x=w.T@F
    Y,Yx,Z,Zx=compress(x,w,4)
    np.testing.assert_allclose(Y.T@F,Yx,atol=5.e-13,rtol=0.)
    np.testing.assert_allclose(Z.T@F,Zx,atol=5.e-13,rtol=0.)
    np.testing.assert_allclose(x.T@x,Yx.T@Yx+Zx.T@Zx,atol=5.e-12,rtol=0.)
    U=np.linalg.qr(rng.normal(size=(6,6)))[0]
    _,Yr,_,Zr=compress(U.T@x,w@U,4)
    np.testing.assert_allclose(Yr.T@Yr,Yx.T@Yx,atol=5.e-12,rtol=0.)
    np.testing.assert_allclose(Zr.T@Zr,Zx.T@Zx,atol=5.e-12,rtol=0.)
    D=rng.normal(size=(15,21))
    E=x.T@x
    labels,quality=groups_for_drop(D,E,3)
    Dl=D.copy();Dl[::2]*=-1.
    labels2,quality2=groups_for_drop(Dl,E,3)
    np.testing.assert_array_equal(labels,labels2)
    np.testing.assert_allclose(quality,quality2)
    np.testing.assert_array_equal(np.bincount(labels),[5,5,5])
    sel,trace=pursue(F,E,7,4)
    value,*_=fit_block(E,F[sel],4)
    np.testing.assert_allclose(value,trace[-1][0],atol=2.e-8,rtol=0.)
    from scipy.linalg import qr
    base=qr(F[:2].T, mode="economic")[0].T
    ids,steps=pursue(F[2:],E,5,4,base=base)
    value,*_=fit_block(E,np.vstack((F[:2],F[2:][ids])),4)
    np.testing.assert_allclose(value,steps[-1][0],atol=2.e-8,rtol=0.)
    assert len(set(sel))==7
    print("PASS: orthogonal channel migration, sign-invariant balanced assignment and exact bordered PSD profile.")
if __name__=="__main__":
    main()
