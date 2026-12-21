"""Fixed FeMoCo: matched alternative Givens coordinate charts at low precision."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.cluster.hierarchy import linkage
from quantized_pursuit import read_target
from precision_compare import metrics
from check_compact_words import screen
from compact_lookup_frontier import case, dfs_dims, mixed_count
from angle_screen import huffman,tree_for
from banked_anf import anf_coefficients,output_basis
from compact_qrom import bit_table
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas

def learned_tree(features,activation):
    n=len(features)
    clusters=list(range(n)); e=[]
    for l,r,_,_ in linkage(features,method="ward"):
        i,j=clusters[int(l)],clusters[int(r)]
        if (j==0) or (i!=0 and activation[j]>activation[i]): i,j=j,i
        e.append((i,j))
        clusters.append(i)
    assert clusters[-1]==0
    return np.asarray(e[::-1])

def run(s14,seed,bvals,out):
    t,p,stock=read_target(s14)
    with np.load(seed,allow_pickle=False) as z: u,w=z["U"],z["W"]
    u=u/np.linalg.norm(u,axis=-1,keepdims=True)
    v=u.reshape(-1,p.n)
    leverage=np.square(w).sum(axis=-1).ravel()
    F=v.T**2*np.sqrt(leverage)
    power=np.square(v.T)@leverage
    unit=F/np.maximum(np.linalg.norm(F,axis=1,keepdims=True),1e-14)
    charts={"stock":stock,"balanced":tree_for(np.arange(p.n)),
            "amplitude_huffman":huffman(v,leverage),
            "coactivation_ward":learned_tree(unit,power)}
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for bits in bvals:
        for name,e in charts.items():
            r,data=metrics(t,p,e,u,w,bits)
            path=out/f"{name}-b{bits}.npz"
            np.savez_compressed(path,**data)
            ex=screen(path)["metrics"]["error_2"]
            np.testing.assert_allclose(ex,r["one_sweep_e2_ha"],rtol=0.,atol=2e-10)
            _,_,_,words,_,check=case(path)
            np.testing.assert_allclose(check["error_2"],ex,rtol=0.,atol=2e-10)
            j=7; n=(len(words)-1).bit_length()
            q,fixed=dfs_dims(n,j*bits,6,0)
            count=sum(fixed+mixed_count(anf_coefficients(output_basis(bit_table(d,bits))[0]),6,0)
                      for d in batch_deltas(words,j))
            row=dict(r,method=name,official_e2_ha=ex,angle_forward_T=count,
                     angle_width=q,J=j,edges=e.tolist(),shape=list(w.shape),
                     seed_sha256=hashlib.sha256(seed.read_bytes()).hexdigest())
            print(json.dumps({k:x for k,x in row.items() if k!="edges"}),flush=True)
            rows.append(row)
    (out/"receipt.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--s14",type=Path,required=True)
    a.add_argument("--seed",type=Path,required=True)
    a.add_argument("--bits",type=int,nargs="+",default=[5,6])
    a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();run(q.s14,q.seed,q.bits,q.out)
