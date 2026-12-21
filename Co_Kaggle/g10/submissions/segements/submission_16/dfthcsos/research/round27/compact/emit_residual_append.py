"""Emit and verify priced FeMoCo b5 lookups, independently of the chemistry gate."""
import argparse
import json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.circuits import read_circuit_family, register_layout
from dfthcsos.verify import load_inputs, evaluate_words
from compact_qrom import bit_table
from compact_lookup_frontier import dfs_dims, mixed_count, score_card
from prefix_dfs import anf_coefficients, output_basis, build_cached_prefix
from rebase_lookup import quotient_rebase, int_words, wrap
from check_words import check
from iterated_basis import refine
from residual_append import BITS, J, SHA, Price, sha

def columns(tab, l, pre):
    t = tab.copy()
    for i, j in pre:
        t[:, j] ^= t[:, i]
    t, ops, _ = quotient_rebase(t, l)
    return t, list(pre) + list(ops)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--refine', action='store_true',
                        help='Also offer candidate-trained CX bases, separate from the cost used in proposal selection.')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    assert sha(args.seed) == SHA
    seed = dict(np.load(args.seed, allow_pickle=False))
    dat = dict(np.load(args.candidate, allow_pickle=False))
    words, u, w, edges = (dat[key] for key in ('actual', 'u', 'w', 'tree_edges'))
    shape = w.shape
    assert int(dat['bits']) == BITS
    np.testing.assert_array_equal(seed['actual'], words[:len(seed['actual'])])
    baseline = np.pad(seed['actual'], ((0, len(words)-len(seed['actual'])), (0, 0)))
    anchored = Price(baseline, shape)
    expected = anchored(words)
    options = []
    for k, d in enumerate(batch_deltas(words, J)):
        tab = bit_table(d, BITS)
        rows = []
        for l, ops in zip((5, 6), anchored.seedops[k], strict=True):
            q, fee = dfs_dims((len(d)-1).bit_length(), J*BITS, l, 0)
            methods = [('anchored', *columns(tab,l,ops)), ('fresh_quotient', *columns(tab,l,[]))]
            if args.refine:
                t, oo, _ = refine(tab, l, 3, 4)
                methods.append(('candidate_iterated', t, oo))
            for method, t, oo in methods:
                tc = int(fee + mixed_count(anf_coefficients(output_basis(t)[0]),l,0))
                rows.append(dict(batch=k,L=l,method=method,T=tc,Q=q,table=t,basis=oo))
        options.append(rows)
    def plans(allow_iterated):
        offers = [[x for x in group if allow_iterated or x['method'] != 'candidate_iterated'] for group in options]
        for width in sorted({x['Q'] for opts in offers for x in opts}):
            selection = [min((x for x in group if x['Q'] <= width), key=lambda x:(x['T'],x['Q'])) for group in offers]
            t = sum(x['T'] for x in selection)
            q = max(x['Q'] for x in selection)
            yield (score_card(shape,BITS,J,t,q,'emitted residual expansion'), selection)
    by_bill=lambda p:p[0]['proxy_lambda52']
    initial = min(plans(False), key=by_bill)[0]
    for key in ('angle_T_pass','angle_width','proxy_lambda52'):
        assert initial[key] == expected[key], (key, initial[key], expected[key])
    bill, selection = min(plans(args.refine), key=by_bill)
    np.savez_compressed(args.out/'submission.npz', angle_words=words)
    receipts=[]
    for row in selection:
        k,l,t,ops = (row[key] for key in ('batch','L','table','basis'))
        c = wrap(build_cached_prefix(int_words(t,BITS),BITS,l,0,compress_output=True),ops)
        assert c.operation_statistics().num_toffoli_like == row['T']
        assert c.num_qubits == row['Q']
        file = args.out/f'angle_k_{k}.kmb'
        c.to_file(file,format='kmb')
        receipts.append(dict({key:value for key,value in row.items() if key not in ('table','basis')},
                             CNOT_basis_pairs=len(ops), sha256=sha(file)))
    arcs = read_circuit_family(args.out)
    layout = register_layout(arcs)
    assert layout.batch_size == J and layout.brot == BITS
    assert (sum(c.operation_statistics().num_toffoli_like for c in arcs),
            max(c.num_qubits for c in arcs)) == (bill['angle_T_pass'],bill['angle_width'])
    check(args.out, seed=52144)
    scope = load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                             Hsym_lower=np.zeros(u.shape[-1]*(u.shape[-1]+1)//2)))
    e2=evaluate_words(scope, words, edges, BITS)['error_2']
    res=dict(candidate_sha256=sha(args.candidate),seed_sha256=SHA,
             scope='Fixed molecular FeMoCo ANGLE only; not a full verifier or official score',
             shape=shape,E2_Ha=e2,gate_Ha=0.020,lookup_exact='PASS',
             cases_all_batches=2*4*(1<<len(layout.selection))*len(arcs),
             selection=receipts,inloop=initial,actual=bill)
    (args.out/'receipt.json').write_text(json.dumps(res,indent=2)+'\n')
    print(json.dumps({k:res[k] for k in ('E2_Ha','lookup_exact','cases_all_batches','inloop','actual')}),flush=True)

if __name__ == '__main__':
    main()
