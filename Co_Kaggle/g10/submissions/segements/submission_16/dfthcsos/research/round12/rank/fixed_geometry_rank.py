"""Fixed FeMoCo b5 words: compare matched PSD factor ranks (C)."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.verify import evaluate_words
from compact_cofit import first_words
from compact_lookup_frontier import score_card, bit_table
from early_templates import nearest_builder
from prefix_dfs import build_cached_prefix
from quantized_pursuit import read_target, fit_block
from rebase_lookup import quotient_rebase,int_words,wrap

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def compile_bill(actual,bits,shape,j):
    counts, widths=[],[]
    for delta in batch_deltas(actual,j):
        if j==9:
            t,pairs,_=quotient_rebase(bit_table(delta,bits),6)
            c=wrap(build_cached_prefix(int_words(t,bits),bits,6,0,compress_output=True),pairs)
        else:
            c=build_cached_prefix(delta,bits,6,0,compress_output=True)
        counts.append(int(c.operation_statistics().num_toffoli_like))
        widths.append(int(c.num_qubits))
    return score_card(shape,bits,j,sum(counts),max(widths),"J9 quotient" if j==9 else "J7 stock")

def cap_start(f,w,c):
    b=len(f)
    if c>=w.shape[1]:
        pad=np.zeros((b,c));pad[:,:w.shape[1]]=w;return pad
    # Preserve the C largest singular components of W^T F exactly, not
    # the largest individual stored columns; W's channel basis is arbitrary.
    l,_,_=np.linalg.svd(w.T@f,full_matrices=False)
    return w@l[:,:c]

def fit(t,pair,u,w,c,nsteps):
    f=pair.feature(u)
    wc=np.stack([cap_start(fg,wg,c) for fg,wg in zip(f,w)])
    z=wc.transpose(0,2,1)@f
    res=t.copy()
    for x in z:res-=x.T@x
    trace=[float(np.linalg.norm(res))]
    for _ in range(nsteps):
        for g in range(len(w)):
            res+=z[g].T@z[g]
            _,wg,x=fit_block(res,f[g],c)
            wc[g]=wg
            z[g].fill(0);z[g,:len(x)]=x
            res-=x.T@x
        trace.append(float(np.linalg.norm(res)))
        assert trace[-1]<=trace[-2]+1e-8
    return wc,trace

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--caps",nargs="+",type=int,default=[8,12,16,20,23])
    p.add_argument("--sweeps",type=int,default=3);a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    with np.load(a.seed,allow_pickle=False) as dat:d=dict(dat)
    bits=int(d["bits"]); mask=int(d["mask"]); tab=d["templates"]
    u,w=d["u"],d["w"]
    project=nearest_builder(tab,bits,mask)
    receipt=dict(scope="fixed FeMoCo E2 and exact lookup only, no full score",seed_sha256=sha(a.seed),s14_sha256=sha(a.s14),sweeps=a.sweeps,rows=[])
    for c in a.caps:
        wc,trace=fit(t,pair,u,w,c,a.sweeps)
        inputs,first=first_words(u,wc,edges,bits)
        actual=np.concatenate((project(first,edges,bits,[],np.arange(pair.n)),d["actual"][pair.n:]))
        m=evaluate_words(inputs,actual,edges,bits)
        np.testing.assert_allclose(m["error_2"],trace[-1],atol=2e-10)
        np.testing.assert_equal(actual&mask,tab)
        exact=[compile_bill(actual,bits,wc.shape,j) for j in (7,9)]
        row=dict(C=c,group_count=wc.shape[0],exact_E2_ha=m["error_2"],trajectory=trace,
                 highest_word_changes=int(np.count_nonzero(actual!=d["actual"])),resources=exact)
        print(c,m["error_2"],[(x["angle_T_pass"],x["proxy_lambda52"]) for x in exact],flush=True)
        receipt["rows"].append(row)
        a.out.write_text(json.dumps(receipt,indent=2)+"\n")

if __name__=="__main__":main()
