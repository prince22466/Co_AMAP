"""Fit an original low-R FeMoCo shape by simultaneous S14 group pairing.

This probes a much larger shape change than the single-group acceptance
fixture. There is no verifier adjustment or borrowed coefficient data.
"""
import argparse,json
from pathlib import Path
import numpy as np
import networkx as nx
from merge_probe import N,I,J,D,feature,compact_initial,optimize
from deepen import angles,polish_fixed_weights
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1


def pair_groups(x):
    r,c,p=x.shape
    flat=x.reshape(r*c,p)
    cross=(flat@flat.T).reshape(r,c,r,c)
    affinity=np.einsum("icjd,icjd->ij",cross,cross)
    norm=np.sqrt(np.diag(affinity))
    graph=nx.Graph()
    graph.add_nodes_from(range(r))
    for j in range(r):
        for i in range(j):
            cos=affinity[i,j]/(norm[i]*norm[j])
            risk=min(norm[i],norm[j])*(1.-max(0.,cos))**2
            graph.add_edge(i,j,weight=float(risk))
    pairs=sorted(tuple(sorted(t)) for t in nx.min_weight_matching(graph))
    used=set(i for pair in pairs for i in pair)
    pairs.extend((i,) for i in range(r) if i not in used)
    return pairs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--setup",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--b",type=int,default=88)
    parser.add_argument("--c",type=int,default=45)
    parser.add_argument("--steps",type=int,default=18)
    parser.add_argument("--sweeps",type=int,default=1)
    parser.add_argument("--bits",type=int,default=12)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    d=np.load(a.setup,allow_pickle=False)
    m=d["m"]
    w=d["w"]; native=d["wb"]-w.sum(axis=1)
    r,b,c=w.shape
    uu=d["u"][N:].reshape(r,b,N)
    x=np.einsum("rbc,rbp->rcp",w,d["f"])
    pairs=pair_groups(x)
    models=[]
    for group in pairs:
        idx=list(group)
        if len(idx)==1:
            # Pad only this singleton; same public rectangular shape.
            u=np.zeros((a.b,N));u[:,0]=1.;u[:b]=uu[idx[0]]
            w1=np.zeros((a.b,a.c))
            _,w0,zref,oorig,p=compact_initial(uu[idx],w[idx],native[idx],b,a.c)
            # All original basis rows were retained in order.
            w1[:b]=w0
        else:
            u,w1,zref,oorig,p=compact_initial(uu[idx],w[idx],native[idx],a.b,a.c)
        znew=w1.T@feature(u)
        models.append((u,w1,zref,oorig,p,znew))
    flat=np.concatenate([x[-1] for x in models],axis=0)
    error=m-flat.T@flat
    before=float(np.linalg.norm(error))
    print(json.dumps({"pairs":pairs,"total_local_shape":[len(models),a.b,a.c],
                      "initial_frobenius_mHa":before*1e3}),flush=True)
    history=[before]
    for sweep in range(a.sweeps):
        # All groups see an exact residual, including every preceding update;
        # prioritize the heaviest reconstructed Gram to improve faster.
        order=np.argsort([-float(np.linalg.norm(z@z.T)) for *_,z in models])
        for k in order:
            u,w,zref,oorig,p,cur=models[k]
            residual=error+cur.T@cur-zref.T@zref
            _,after,offset,fit=optimize(u,w,zref,oorig,p,residual,a.steps,
                                       shift_weight=.004)
            new=after[2]
            residual_exact=error+cur.T@cur-new.T@new
            proposed=float(np.linalg.norm(residual_exact))
            if proposed < history[-1]:
                error=residual_exact
                models[k]=(after[0],after[1],zref,oorig,p,new)
                history.append(proposed)
            else:
                history.append(history[-1])
            print(json.dumps({"sweep":sweep,"group":pairs[k],
                "error2":history[-1],"shift_disruption":after[4],"iterations":int(fit.nit)}),flush=True)
        np.savez_compressed(a.out/f"checkpoint-{sweep+1}.npz",
               U=np.stack([m[0] for m in models]),W=np.stack([m[1] for m in models]),
               offset=np.stack([m[3]@m[4] for m in models]))
    nR=len(models)
    resources=SpinFreeData_V1(nR,a.b,a.c,N,10,a.bits)
    lowT=resources.outer_state_prep()+resources.inner_state_prep()+resources.givens_rotations()
    ro,ri=resources.outer_state_prep_qubit_cost(),resources.inner_state_prep_qubit_cost()
    q=ro["persistent"]+ri["persistent"]+max(ro["temporary"],ri["temporary"])+a.bits
    summary={"shape":[nR,a.b,a.c],"source":"S14-only projector initialization",
             "continuous_error2_before":before,"continuous_error2_after":history[-1],
             "lambda_eff_floor_zero_angle_T_J1_score":46.78617959252637*lowT*q,
             "loss_history":history,"passes_e2_before_quantization":bool(history[-1]<=.02)}
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)
if __name__=="__main__":
    main()
