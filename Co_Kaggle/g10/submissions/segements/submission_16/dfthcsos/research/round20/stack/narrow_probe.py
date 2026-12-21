"""Probe high-R/B7 FeMoCo effective two-channel pencils using fixed rank references."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from dfthcsos.verify import evaluate_words, load_inputs
from quantized_pursuit import read_target, quantize
from spectral_frames import density_spectrum, optimize_clusters, polarization, chart_fit
from group_witness import witness


def frame(mats,density,values,sel,method):
    if method=="polar":
        _,basis=eigh((values[sel]**.65@density[sel]).reshape(76,76),check_finite=False)
        basis=basis[:,-3:][:,::-1]
        q=basis[:,0]
        ext=mats[sel[0]]@q; ext-=basis@(basis.T@ext)
        ext/=np.linalg.norm(ext)
        return np.vstack((polarization(basis),(q+ext)/np.sqrt(2)))
    if method=="individual":
        out=[]
        for i,k in zip(sel,(4,3),strict=True):
            z,v=eigh(mats[i],check_finite=False)
            out.append(v[:,np.argsort(-np.abs(z),kind="stable")[:k]].T)
        return np.vstack(out)
    raise ValueError(method)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("control",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--groups",type=int,default=145);p.add_argument("--sweeps",type=int,default=3)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    t,pair,edges=read_target(a.s14)
    with np.load(a.control,allow_pickle=False) as dat:
        one=dat["actual"][:76]; srcbits=int(dat["bits"])
        np.testing.assert_array_equal(edges,dat["tree_edges"])
    vals,mats,dens,tail=density_spectrum(t,a.groups,2,pair)
    print("unstructured floor",tail,flush=True)
    controls=[("individual",np.arange(a.groups*2).reshape(a.groups,2)),
              ("individual",optimize_clusters(dens,(a.groups,2),vals)),
              ("polar",optimize_clusters(dens,(a.groups,2),vals))]
    info=dict(scope=__doc__,s14_sha256=sha(a.s14),one_body_control_sha256=sha(a.control),
              shape=[a.groups,7,2],fitted_sweeps=a.sweeps,unstructured_tail=tail,arms=[])
    for idx,(mode,assign) in enumerate(controls):
        u=np.stack([frame(mats,dens,vals,sel,mode) for sel in assign])
        _,cont,_=chart_fit(t,pair.feature(u),2,a.sweeps)
        print(idx,mode,"continuous",cont[-1],flush=True)
        words,uq=quantize(u.reshape(-1,76),edges,8)
        uq=uq.reshape(u.shape)
        table=np.concatenate((one<<(8-srcbits),words))
        feats=pair.feature(uq)
        w,trace,_=chart_fit(t,feats,2,a.sweeps)
        obs=evaluate_words(load_inputs(dict(U=uq,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                          Hsym_lower=np.zeros(2926))),table,edges,8)
        np.testing.assert_allclose(obs["error_2"],trace[-1],atol=2e-8,rtol=0.)
        # Group-aware rejection, limited to a first witness step across all 145 groups.
        # Resource compilation is not attempted on chemistry-rejected geometries.
        bound=witness(t,feats,1)
        dst=a.out/f"arm{idx}.npz"
        np.savez_compressed(dst,bits=8,u=uq,w=w,tree_edges=edges,words=words.reshape(a.groups,7,75),actual=table)
        info["arms"].append(dict(mode=mode,assign=("adjacent" if idx==0 else "balanced density matching"),
                   continuous_trace=cont,b8_trace=trace,official_word_E2_ha=obs["error_2"],
                   group_blind_bound_ha=bound["same_geometry_group_blind_floor_Ha"],
                   group_aware_bound_ha=bound["combined_floor_Ha"],witness=bound["best"],
                   archive_sha256=sha(dst)))
        (a.out/"receipt.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
        print(idx,mode,"official b8",obs["error_2"],"group-aware bound",bound["combined_floor_Ha"],flush=True)


if __name__=="__main__":
    main()
