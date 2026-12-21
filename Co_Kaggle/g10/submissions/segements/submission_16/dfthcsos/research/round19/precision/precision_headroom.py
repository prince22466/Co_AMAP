"""Static and exact FeMoCo lookup headroom with a lossless precision lift."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import load_inputs,evaluate_words
from compact_lookup_frontier import score_card, dfs_dims, mixed_count
from compact_qrom import bit_table
from prefix_dfs import anf_coefficients,output_basis
from rebase_lookup import quotient_rebase,emit

def best_layout(words,bits,shape):
    n=(len(words)-1).bit_length()
    best=[]; counts=[]
    for j in range(4,13):
        configs=[(l,k,*dfs_dims(n,j*bits,l,k)) for l in (4,5,6)
                 for k in (0,1,2) if n>=l+k]
        configs=[v for v in configs if v[2]<=128]
        if not configs:continue
        tables=[bit_table(x,bits) for x in batch_deltas(words,j)]
        source=[anf_coefficients(output_basis(t)[0]) for t in tables]
        qs={(i,l):anf_coefficients(output_basis(quotient_rebase(t,l)[0])[0])
            for i,t in enumerate(tables) for l in sorted({v[0] for v in configs})}
        opts=[[] for _ in tables]
        for l,k,q,fee in configs:
            for i in range(len(tables)):
                for name,coeff in [('stock',source[i]),('quotient',qs[i,l])]:
                    opts[i].append((mixed_count(coeff,l,k)+fee,q,l,k,name))
        for cap in sorted({v[2] for v in configs}):
            stack=[min(x for x in o if x[1]<=cap) for o in opts]
            asks=[dict(T=t,Q=q,low=l,prefix=k,method=m) for t,q,l,k,m in stack]
            best.append(score_card(shape,bits,j,sum(a['T'] for a in asks),max(a['Q'] for a in asks),
                                  'bounded mixed',layout=asks))
        counts.append([j,len(configs)])
    return min(best,key=lambda r:r['proxy_lambda52']),counts

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path)
    p.add_argument('out',type=Path);p.add_argument('--bits',type=int,nargs='+',default=[6,7,8,9]);a=p.parse_args()
    with np.load(a.archive,allow_pickle=False) as dat:d=dict(dat)
    r,b,c=d['w'].shape
    a.out.mkdir(parents=True,exist_ok=True)
    inputs=load_inputs(dict(U=d['u'],W=d['w'],H2_I=d['w'].sum(axis=1),H1_I=np.array(0.),
                           Hsym_lower=np.zeros(76*77//2)))
    out=dict(archive_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),shape=[r,b,c],rows=[])
    for bits in a.bits:
        assert bits>=int(d['bits'])
        words=np.left_shift(d['actual'],bits-int(d['bits']))
        ux=reconstruct_u_vectors(words[76:]/(1<<(bits-1)),d['tree_edges']).reshape(r,b,76)
        np.testing.assert_allclose(ux,d['u'],rtol=0.,atol=5e-14)
        metric=evaluate_words(inputs,words,d['tree_edges'],bits)
        if out['rows']:
            np.testing.assert_allclose(metric['error_2'],out['rows'][0]['E2_ha'],atol=2e-8,rtol=0.)
        best,counts=best_layout(words,bits,(r,b,c))
        stats=emit(words,bits,best,a.out/f'exact-{bits}')
        info=dict(bits=bits,E2_ha=metric['error_2'],tested_configs=counts,best=best,exact=stats)
        out['rows'].append(info)
        (a.out/'receipt.json').write_text(json.dumps(out,indent=2)+'\n')
        print(bits,metric['error_2'],best['J'],best['angle_T_pass'],best['angle_width'],best['proxy_lambda52'],flush=True)

if __name__=='__main__':main()
