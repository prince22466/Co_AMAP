"""Profile capped PSD refits on one fixed decoded FeMoCo geometry."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm
from quantized_pursuit import read_target
from dfthcsos.verify import heuristic_costs
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors


def local_psd(h, cap):
    d,z=eigh((h+h.T)*.5, check_finite=False)
    k=np.flatnonzero(d>0.)[-cap:]
    return np.sqrt(d[k])[:,None]*z[:,k].T


def refit(H, F, w, caps, sweeps, return_weights=False):
    r,b,n=F.shape
    bases=[]
    inverses=[]
    for f in F:
        ll,s,v=np.linalg.svd(f,full_matrices=False)
        keep=s>max(1.e-14,2.e-10*s[0])
        bases.append(v[keep])
        inverses.append(ll[:,keep]/s[keep])
    x0=w.transpose(0,2,1)@F
    z0=[x@p.T for x,p in zip(x0,bases)]
    for x,z,p in zip(x0,z0,bases):
        assert norm(x-z@p)<1.e-10
    hh=[p@H@p.T for p in bases]
    cross=[[p@q.T for q in bases] for p in bases]
    out={}
    weights={}
    def exact(Z):
        X=np.concatenate([z@p for z,p in zip(Z,bases)])
        return float(norm(H-X.T@X))
    for k in caps:
        assert k>0
        # The same incumbent seed, best capped approximation to each PSD
        # group contribution locally in its orthonormal coordinates.
        Z=[local_psd(z.T@z,k) for z in z0]
        if k>=w.shape[-1]:
            np.testing.assert_allclose(exact(Z),exact(z0),atol=2.e-10,rtol=0.)
        local=[m.copy() for m in hh]
        for j,z in enumerate(Z):
            for i in range(r):
                zz=z@cross[j][i]
                local[i]-=zz.T@zz
        trace=[exact(Z)]
        for t in range(sweeps):
            for i in (range(r) if t%2==0 else reversed(range(r))):
                old=Z[i]
                nxt=local_psd(local[i]+old.T@old,k)
                for j in range(r):
                    op=old@cross[i][j]
                    np_=nxt@cross[i][j]
                    local[j]+=op.T@op-np_.T@np_
                Z[i]=nxt
            trace.append(exact(Z))
            assert trace[-1]<=trace[-2]+2.e-10
        out[k]=dict(E2_trace_Ha=trace,basis_ranks=[len(x) for x in bases],
                    final_group_ranks=[len(z) for z in Z])
        if return_weights:
            W=np.zeros((r,b,k))
            for i,(V,z,inv) in enumerate(zip(bases,Z,inverses)):
                W[i,:,:len(z)]=inv@z.T
                np.testing.assert_allclose(W[i].T@F[i],np.pad(z@V,((0,k-len(z)),(0,0))),
                                           rtol=0.,atol=2.e-9)
            weights[k]=W
        print(k,trace,flush=True)
    return (out,weights) if return_weights else out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path)
    p.add_argument("resources",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--caps",type=int,nargs="+",default=[20,24,28,32,40,48,59])
    p.add_argument("--sweeps",type=int,default=5)
    a=p.parse_args()
    t=np.diag([1.,.5,.4]);f=np.eye(3).reshape(1,3,3);w=np.zeros((1,3,2))
    chk=refit(t,f,w,[1,2],2)
    np.testing.assert_allclose([chk[k]["E2_trace_Ha"][-1] for k in [1,2]],[np.hypot(.5,.4),.4],atol=5.e-13)
    H,pair,_=read_target(a.s14)
    d=np.load(a.archive,allow_pickle=False)
    r,b,c=d["w"].shape
    ar=next(iter(json.loads(a.resources.read_text())["arms"].values()))
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    assert ar["archive_sha256"]==sha(a.archive)
    card=ar["exact_official_resources"]
    forward=card["angles_toffoli_per_pass"]
    tmp=card["angles_qubits"]-card["angles_selection_qubits"]-card["angles_persistent_qubits"]
    words=d["angle_words"] if "angle_words" in d else d["actual"]
    u=reconstruct_u_vectors(words[pair.n:]/(1<<(int(d["bits"])-1)),d["tree_edges"]).reshape(r,b,pair.n)
    np.testing.assert_allclose(u,d["u"],rtol=0.,atol=5.e-14)
    res=refit(H,pair.feature(u).reshape(r,b,-1),d["w"],a.caps,a.sweeps)
    target=3355599588.3155375/(1.851791184745198+3.)
    for k,row in res.items():
        fixed=heuristic_costs(76,r,b,k,int(d["bits"]))
        total=2*forward+fixed["toffoli"]
        q=fixed["persistent_qubits"]+card["angles_persistent_qubits"]+max(fixed["temporary_qubits"],tmp)
        row.update(shape=[r,b,k],total_T=total,total_Q=q,
                   incumbent_lambda_scenario=ar["metrics"]["lambda_eff"],
                   cost_at_incumbent_lambda_scenario=total*q*ar["metrics"]["lambda_eff"],
                   max_lambda_for_round=target/(total*q))
    assert res[c]["total_T"]==card["toffoli"] and res[c]["total_Q"]==card["qubits"]
    a.out.write_text(json.dumps(dict(s14_sha256=sha(a.s14),archive_sha256=sha(a.archive),
        lookup_resources_receipt_sha256=sha(a.resources),lookup_T_per_pass=forward,
        sweeps_equal=a.sweeps,known_answer="rank-1/rank-2 diagonal toy PASS",arms=res,
        scope="Fixed E2 geometry profiled coefficients only. ANGLE counts unchanged. E1 and physical lambda would need refitting; costs use a labeled incumbent-lambda scenario."),indent=2)+"\n")

if __name__=="__main__":
    main()
