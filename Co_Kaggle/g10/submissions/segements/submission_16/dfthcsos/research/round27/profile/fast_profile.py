"""Gram/Cholesky variable projection for full-row-rank FeMoCo feature groups."""
import numpy as np
from scipy.linalg import cholesky, eigh, solve_triangular
from joint_quantized import forward, reverse
from profiled_angles import profile as stable_profile


def profile(angles,res,pair,edges,c,penalty,curve,h,full=False):
    """Same molecular objective and derivatives; the tall SVD is the fallback."""
    u,tape=forward(angles,edges,pair.n)
    f=pair.feature(u)
    g=f@f.T
    try:
        l=cholesky(g,lower=True,check_finite=False)
        # Cholesky diagonal alone is not a condition-number estimator.
        # The infinity norm of L^{-1} catches near singular dependence
        # distributed over many rows as well as tiny individual pivots.
        li=solve_triangular(l,np.eye(len(f)),lower=True,check_finite=False)
        if np.linalg.norm(li,np.inf)>1.e3:
            return stable_profile(angles,res,pair,edges,c,penalty,curve,h,full)
    except np.linalg.LinAlgError:
        return stable_profile(angles,res,pair,edges,c,penalty,curve,h,full)
    fr=f@res
    rg=li@(fr@f.T)@li.T
    ev,v=eigh((rg+rg.T)*.5,check_finite=False,
              subset_by_index=(max(0,len(f)-c),len(f)-1))
    take=ev>0.
    z=v[:,take]*np.sqrt(ev[take])
    w=li.T@z
    x=w.T@f
    loss=-float(np.vdot(ev[take],ev[take]))
    if full:
        ww=np.zeros((len(f),c))
        xx=np.zeros((c,f.shape[1]))
        ww[:,:len(z.T)]=w
        xx[:len(z.T)]=x
        return loss,u,ww,xx,tape
    gx=4.*((x@x.T)@x-w.T@fr)
    deriv=pair.unpack(w@gx)
    du=2*np.einsum("...ij,...j->...i",deriv,u,optimize=True)
    dg=reverse(du,tape,edges)
    if penalty:
        k=2.*np.pi/h
        loss+=penalty/k**2*np.sum(curve*(1.-np.cos(k*angles)))
        dg+=penalty/k*curve*np.sin(k*angles)
    return loss,dg


def main():
    """Run the pinned legacy wave policy with the new profile kernel only."""
    import wave_profile
    wave_profile.profile=profile
    wave_profile.__doc__=__doc__+" Uses the unchanged R26 b7 proposal/acceptance schedule."
    wave_profile.main()


if __name__=="__main__":
    main()
