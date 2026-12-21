"""One-group growth diagnostic on fixed molecular FeMoCo residuals.

Bounds freeze the incumbent Hamiltonian. They do not address removing,
moving or jointly retraining incumbent groups, and do not give chemistry
or circuit acceptance. A molecular candidate is not generated.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from frozen_dictionary import target
from quantized_pursuit import PairBasis, quantize, fit_block


def measurements(residual, pair, edges, bits, widths, channels):
    e,v=eigh(residual,check_finite=False)
    positive=e>0
    e,v=e[positive][::-1],v[:,positive][:,::-1]
    ec=np.cumsum(e**2)
    modes=pair.unpack(v.T)
    # Any B-orbital group's matrices have both sides in a common orbital
    # subspace S of dimension <=B. Frobenius squared of the compressed
    # PSD residual is bounded above by sum_l(e_l^2 ||S Y_l S||_F^2),
    # which is itself <= tr(S sum_l e_l^2 Y_l^2). The top-B covariance
    # eigensum maximizes this last, looser expression over all such S.
    basis=np.einsum("l,lxy,lyz->xz",e**2,modes,modes,optimize=True)
    b,d=eigh(basis,check_finite=False)
    cumulative=np.cumsum(np.maximum(b[::-1],0))
    total_positive=float(ec[-1])
    residual2=float(np.sum(residual**2))
    np.testing.assert_allclose(float(cumulative[-1]),total_positive,atol=2e-10,rtol=0.)
    axis_value,axis=eigh(modes[0],check_finite=False)
    order=np.argsort(np.abs(axis_value))[::-1]
    densities = []
    for width in widths:
        measures=[]
        selections=[("positive-spectrum covariance",d[:,-width:].T),
                    ("top residual mode orbitals",axis[:,order[:width]].T)]
        for cap in channels:
            if cap>width: continue
            rank_only=float(ec[min(cap,len(ec))-1])
            support_only=float(cumulative[width-1])
            combined=min(rank_only,support_only)
            results=[]
            for name,new in selections:
                words,orb=quantize(new,edges,bits)
                decoded=reconstruct_u_vectors(words/(2**(bits-1)),edges)
                np.testing.assert_allclose(decoded,orb,atol=2e-11,rtol=0)
                gain,w,z=fit_block(residual,pair.feature(orb),cap)
                after=float(np.linalg.norm(residual-z.T@z))
                np.testing.assert_allclose(after**2,residual2-gain,atol=2e-10,rtol=0.)
                if gain>combined+2e-10: raise AssertionError((gain,combined))
                results.append(dict(method=name,gain_squared_ha2=gain,
                                    residual_energy_removed_percent=100.*gain/residual2,
                                    residual_e2_ha=after))
            measures.append(dict(C=cap,rank_only_possible_gain_squared_ha2=rank_only,
                 joint_orbital_support_upper_gain_squared_ha2=support_only,
                 upper_residual_energy_removed_percent=100.*combined/residual2,
                 min_e2_if_only_one_group_added_ha=float(np.sqrt(max(0.,residual2-combined))),
                 measured=results))
        densities.append(dict(B=width,control_e2=float(np.sqrt(residual2)),
                               top_mode_B_orbital_capture=float(np.sum(axis_value[order[:width]]**2)),
                               rows=measures))
    negative2=max(0.,residual2-total_positive)
    return dict(control_e2_ha=float(np.sqrt(residual2)),positive_residual_components=len(e),
                negative_residual_energy_percent=100.*negative2/residual2,
                min_e2_for_unlimited_psd_addition_ha=float(np.sqrt(negative2)),
                group_options=densities)


def run(path, setup, widths, channels):
    n,i,j,scale,G=setup
    assert n==76
    pair=PairBasis(n)
    with np.load(path,allow_pickle=False) as d:
        w,bits,words,edges=(d[k] for k in ("w","bits","words","tree_edges"))
    bits=int(bits)
    r,b,c=w.shape
    u=reconstruct_u_vectors(words.reshape(-1,n-1)/(2**(bits-1)),edges).reshape(r,b,n)
    f=u[:,:,i]*u[:,:,j]*scale
    x=(w.swapaxes(1,2)@f).reshape(r*c,-1)
    E=G-x.T@x
    rows=measurements(E,pair,edges,bits,widths,channels)
    return dict(shape=list(w.shape),bits=bits,source=path.name,
         source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),measurements=rows)


def self_test():
    pair=PairBasis(3)
    v=np.eye(3)
    f=pair.feature(v)
    res=f.T@np.diag([3.,2.,1.])@f
    d=measurements(res,pair,np.array([[0,1],[0,2]]),5,[1,2,3],[1,2,3])
    np.testing.assert_allclose([d["group_options"][i]["rows"][i]["min_e2_if_only_one_group_added_ha"] for i in range(3)],
                               [np.sqrt(5),1.,0.],rtol=0,atol=1e-10)
    mixed=f.T@np.diag([3.,2.,-1.])@f
    m=measurements(mixed,pair,np.array([[0,1],[0,2]]),5,[3],[3])
    np.testing.assert_allclose(m["min_e2_for_unlimited_psd_addition_ha"],1.,rtol=0,atol=1e-10)
    print("known diagonal molecular fixtures: rank/support bounds and negative-tail floor agree",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--g10",type=Path)
    p.add_argument("--fcidump",type=Path)
    p.add_argument("--cases",type=Path,nargs="+")
    p.add_argument("--out",type=Path)
    p.add_argument("--widths",type=int,nargs="+",default=[22,25,30])
    p.add_argument("--channels",type=int,nargs="+",default=[12,18,22,24,30])
    p.add_argument("--selftest",action="store_true")
    a=p.parse_args()
    if a.selftest: self_test()
    if a.cases:
        setup=target(a.g10,a.fcidump)
        rows=[]
        for path in a.cases:
            row=run(path,setup,a.widths,a.channels)
            rows.append(row)
            a.out.write_text(json.dumps({"scope":__doc__,"results":rows},indent=2,allow_nan=False)+"\n")
            print(json.dumps(row,allow_nan=False),flush=True)
