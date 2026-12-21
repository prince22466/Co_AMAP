"""Finite FeMoCo proof of a physically nontrivial, exact-budget b6 offset."""
import argparse
import json
from pathlib import Path
import numpy as np
from quantized_pursuit import read_target
from unlock_sixth import bill, emit, official, orbit, sha
from window_atlas import offsets, refit_global, windows
from group_witness import witness


def verify_fixture():
    source=np.zeros((696,75),dtype=np.int64)
    good=source.copy()
    good[128:192,3]^=5
    offsets(source,good,76)
    for wrong in [(128,191),(64,128),(640,696)]:
        other=source.copy()
        other[slice(*wrong),3]^=5
        try: offsets(source,other,76)
        except AssertionError: pass
        else: raise AssertionError(f'failed to reject window {wrong}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--window',type=int,default=8)
    p.add_argument('--angle',type=int,default=21)
    p.add_argument('--offset',type=int,default=3)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    verify_fixture()
    t,pair,edges=read_target(a.source)
    with np.load(a.archive,allow_pickle=False) as dat:
        source,w=dat['actual'].copy(),dat['w'].copy()
        np.testing.assert_array_equal(edges,dat['tree_edges'])
        assert int(dat['bits'])==6
    n=pair.n
    r,b,c=w.shape
    assert a.window in windows(n,len(source))
    edit=source.copy()
    edit[64*a.window:64*(a.window+1),a.angle]^=a.offset
    offsets(source,edit,n)
    orig=orbit(source[n:],edges).reshape(r,b,n)
    new=orbit(edit[n:],edges).reshape(r,b,n)
    changed=int(np.sum(np.abs(np.sum(orig*new,axis=-1))<1e-14+1-4e-14))
    assert changed>0
    before=bill(source,(r,b,c))
    after=bill(edit,(r,b,c))
    assert before==after
    a.out.mkdir(parents=True,exist_ok=True)
    stats=[]
    groups=np.unique((np.arange(64*a.window,64*(a.window+1))-n)//b)
    for name,words,u in [('frozen',source,orig),('edited',edit,new)]:
        f=pair.feature(u)
        ww=w.copy()
        x=ww.transpose(0,2,1)@f
        refit_global(t,x,ww,f,groups,c)
        err,verified=official(words,ww,pair,edges,b)
        np.testing.assert_allclose(verified,u,rtol=0.,atol=5e-14)
        np.testing.assert_allclose(err,np.linalg.norm(t-np.concatenate(x).T@np.concatenate(x)),rtol=0.,atol=2e-9)
        lower=witness(t,f,16)
        stats.append(dict(arm=name,E2_Ha=err,group_relaxed_lower_Ha=lower['combined_floor_Ha']))
    out=dict(scope='fixed FeMoCo E2 and exact lookup only',source_sha256=sha(a.source),
             seed_sha256=sha(a.archive),window=a.window,angle=a.angle,offset=a.offset,
             groups=groups.tolist(),live_projectors_changed=changed,events=stats,
             exact_static_bills_before_equal_after=True,J8_card=after[1])
    out['emitted_counts']=emit(edit,after[1],a.out/'exact-j8',a.check)
    out['dirty_XOR_undo_padding_check']='PASS' if a.check else 'not run'
    (a.out/'receipt.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out,flush=True)


if __name__=='__main__': main()
