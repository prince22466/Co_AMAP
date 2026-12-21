"""Preserve leading b6 group channel cores, complete all groups from residual coupling."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.linalg import svd,qr
from scipy.optimize import linear_sum_assignment
from quantized_pursuit import read_target
from unlock_sixth import bill,official,orbit,sha
from group_witness import witness
from response_partition import accum_fit

def core_basis(f,z,count):
    # Select rows which preserve the current group's learned channel span.
    # Row-coefficient magnitudes alone depend on the conditioning of the chart.
    fr=f.copy()
    chosen=[]
    for _ in range(count):
        energy=np.square(fr@z.T).sum(axis=1)
        n2=np.square(fr).sum(axis=1)
        score=np.divide(energy,n2,out=np.full_like(energy,-np.inf),where=n2>1.e-14)
        score[chosen]=-np.inf
        pick=int(np.argmax(score)); chosen.append(pick)
        if n2[pick]>1.e-14:
            q=fr[pick]/np.sqrt(n2[pick]);fr-=np.outer(fr@q,q)
    return chosen

def slot_assignment(gain):
    gain=np.asarray(gain)
    g,picked=linear_sum_assignment(-gain)
    np.testing.assert_array_equal(g,np.arange(gain.shape[0]))
    return picked

def breadth(h,old,w,lib,cores,sweeps):
    r,b,c=w.shape
    feats=old[np.arange(r)[:,None],cores]
    wc,trace=accum_fit(h,feats,np.zeros((r,feats.shape[1],c)),c,sweeps,range(r))
    selected=[[] for _ in range(r)]
    occupied=np.zeros(len(lib),dtype=bool)
    n2=np.square(lib).sum(axis=1)
    admitted=[]
    for _ in range(b-cores.shape[1]):
        z=wc.transpose(0,2,1)@feats
        above=h-z.reshape(-1,h.shape[0]).T@z.reshape(-1,h.shape[0])
        le=lib@above
        base=np.einsum('ij,ij->i',lib,le)
        gain=[]
        for fg in feats:
            _,sg,v=svd(fg,full_matrices=False)
            q=v[sg>max(1.e-13,sg[0]*2.e-10)].T
            lq=lib@q;rq=le@q;mid=q.T@above@q
            lr=lq@mid
            out=rq-lr
            norm2=np.maximum(0., n2-np.square(lq).sum(axis=1))
            diag=base+np.einsum('ij,ij->i',lq,lr-2*rq)
            # Exact squared gain for freely signed blocks in this one new
            # direction (old in-block terms ignored). Favor positive new
            # diagonal because the final completion has PSD, not signed, weights.
            score=2*np.square(out).sum(axis=1)/np.maximum(norm2,1.e-10)
            score+=np.square(np.maximum(diag,0.)/np.maximum(norm2,1.e-10))
            score[occupied|(norm2<1.e-9)]=-1.e30
            gain.append(score)
        gain=np.stack(gain)
        picked=slot_assignment(gain)
        vals=gain[np.arange(r),picked]
        if np.any(vals<0):raise RuntimeError('no eligible independent completion')
        for g,i in enumerate(picked):selected[g].append(int(i))
        occupied[picked]=True
        admitted.append(float(vals.sum()))
        feats=np.concatenate([feats,lib[picked,None,:]],axis=1)
        wc=np.pad(wc,((0,0),(0,1),(0,0)))
        wc,_=accum_fit(h,feats,wc,c,1,range(r))
    return np.array(selected),trace,admitted

def place(original,cores,selected):
    r,b,_=original.shape
    moved=original.copy()
    for g in range(r):
        tail=np.setdiff1d(np.arange(b),cores[g])
        # Exact slot matching, prioritizing familiar low-bit words.
        old=original[g,tail]
        dist=np.count_nonzero(old[:,None,:]!=selected[g,None,:,:],axis=-1)
        ii,jj=linear_sum_assignment(dist)
        assert np.array_equal(ii,np.arange(len(tail)))
        moved[g,tail]=selected[g,jj]
    return moved

def main(a):
    t,pair,edges=read_target(a.source)
    with np.load(a.exact) as inp:d=dict(inp)
    r,b,c=d['w'].shape;n=pair.n
    base=d['actual'][n:].reshape(r,b,-1)
    extra=[]
    for p in a.pool:
        with np.load(p) as inp:
            np.testing.assert_array_equal(inp['tree_edges'],edges)
            assert int(inp['bits'])==6
            extra.append(inp['actual'][n:])
    libwords=np.unique(np.concatenate([base.reshape(r*b,-1),*extra]),axis=0)
    oldf=pair.feature(d['u'])
    libf=pair.feature(orbit(libwords,edges))
    # Keep untruncated QR for the global span screen, favorable to the model.
    q=qr(libf.T,mode='economic',check_finite=False)[0]
    eps=float(np.linalg.norm(libf.T-q@(q.T@libf.T))/np.linalg.norm(libf))
    assert eps<2.e-12
    h=q.T@t@q;h=(h+h.T)*.5
    old=oldf@q; lib=libf@q
    libmap={row.tobytes():i for i,row in enumerate(libwords)}
    oldmap=np.array([libmap[row.tobytes()] for row in base.reshape(r*b,-1)]).reshape(r,b)
    spanmiss=float(np.sqrt(max(0.,np.vdot(t,t).real-np.vdot(h,h).real)))
    oldz=d['w'].transpose(0,2,1)@old
    cores=np.array([core_basis(f,z,a.core) for f,z in zip(old,oldz)])
    picked,coretrace,merit=breadth(h,old,d['w'],lib,cores,a.sweeps)
    possible=[('frozen',base),('core-cross',place(base,cores,libwords[picked]))]
    a.out.mkdir(parents=True,exist_ok=True)
    result=dict(source_sha256=sha(a.source),input_sha256=sha(a.exact),
                pool_sha256=[sha(p) for p in a.pool],
                shape=[r,b,c],core_width=a.core,matched_sweeps=a.sweeps,
                library_unique_words=len(libwords),untruncated_QR_span_relative_residual=eps,
                all_library_lower_bound_Ha=spanmiss,admitted_response_squared=merit,
                external_only_selected=int(np.count_nonzero(~np.isin(picked,oldmap))),
                core_matched_trace_Ha=np.hypot(coretrace,spanmiss).tolist(),arms=[])
    for name,p in possible:
        actual=np.concatenate([d['actual'][:n],p.reshape(r*b,-1)])
        gf=pair.feature(orbit(actual[n:],edges).reshape(r,b,n))
        wc,trace=accum_fit(h,gf@q,np.zeros_like(d['w']),c,a.sweeps,range(r))
        E2,decoded=official(actual,wc,pair,edges,b)
        np.testing.assert_allclose(E2,np.hypot(trace[-1],spanmiss),rtol=0.,atol=2.e-8)
        f=witness(t,gf,a.witness_sweeps)
        assert f['combined_floor_Ha']<E2+1.e-8
        path=a.out/f'{name}.npz'
        np.savez_compressed(path,actual=actual,u=decoded,w=wc,tree_edges=edges,bits=6,words=p)
        row=dict(arm=name,moved_rows=int(np.count_nonzero(np.any(p!=base,axis=-1))),
                 groups_changed=int(np.count_nonzero(np.any(p!=base,axis=(1,2)))),
                 exact_word_E2_Ha=E2,matched_trace_Ha=np.hypot(trace,spanmiss).tolist(),
                 group_PSD_floor_Ha=f['combined_floor_Ha'],group_floor_sweep=f['best']['sweep'],
                 exact_encoded_lookup_bills=bill(actual,wc.shape),output_sha256=sha(path))
        result['arms'].append(row)
        (a.out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in row.items() if k != 'exact_encoded_lookup_bills'}),flush=True)

def test():
    f=np.array([[1.,0.],[0.,1.],[2.,0.]])
    assert core_basis(f,np.array([[0.,3.],[1.,0.]]),1)==[1]
    np.testing.assert_equal(slot_assignment([[5.,4.,0.],[6.,0.,0.]]),[1,0])
    words=np.arange(12).reshape(2,3,2)
    np.testing.assert_equal(place(words,np.array([[1],[0]]),np.array([words[0,[2,0]],words[1,[2,1]]])),words)
    print('PASS: channel-core pivot, capacity-exact contention and stable slots')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path);p.add_argument('--exact',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--pool',type=Path,nargs='*',default=[])
    p.add_argument('--sweeps',type=int,default=5);p.add_argument('--witness-sweeps',type=int,default=8)
    p.add_argument('--core',type=int,default=24);p.add_argument('--test',action='store_true')
    a=p.parse_args()
    if a.test:test()
    else:main(a)
