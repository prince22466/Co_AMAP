"""Recheck both Boolean traces against the pinned donor; no solver, no propagation."""
from decide import (Path, json, sys, group, digest, COVER_SHA, make_graph,
                    cover_check, audit_trace, FORCE)

def replay(src):
    h=Path(__file__).resolve().parent
    receipt=json.loads((h/'out/result.json').read_text())
    assert receipt['registration']=='75d707e'
    assert receipt['decision']=='infeasible-by-verified-propagation'
    assert receipt['eps']=='1e-8' and tuple(receipt['forced'])==FORCE
    blob=(h.parent/'carve530/out/cliques.json').read_bytes()
    assert digest(blob)==COVER_SHA==receipt['cover_sha']
    proof=json.loads(blob)
    raw=group(src,577)
    assert digest(raw)==proof['source_sha']==receipt['source_sha']
    meta={}
    v,adj=make_graph(raw,meta)
    weights,clauses,_=cover_check(proof,adj,meta)
    for k in ('options','conflicts','weight','bonus','required_cliques','two_capacity'):
        assert meta[k]==receipt[k]
    tb=(h/'out/trace.json').read_bytes()
    assert digest(tb)==receipt['trace_hash']
    long=json.loads(tb);end=tuple(receipt['conflict'])
    assert len(long)==receipt['fixed']==88 and end==('clique',39)
    short=audit_trace(long,end,adj,weights,clauses)
    assert short==receipt['reduced_trace'] and len(short)==26
    assert audit_trace(short,end,adj,weights,clauses)==short
    assert clauses[39]==((96,109,146,111),1)
    assert all([a,0] in [t[:2] for t in short] for a in clauses[39][0])
    print('Verified: 3703+7=7*530; 88 and 26-step traces; required clique 39 has no selectable option.')

if __name__=='__main__':replay(Path(sys.argv[1]))
