"""Fit restricted binary-address cubes of FeMoCo angle words under exact resource pricing."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import norm
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target
from teacher_union import global_projection_floor, word_e2
from residual_append import SHA, BITS, CAP, Price, pool, prior, recv, train, sha

def decode(words,edges):
    return reconstruct_u_vectors(words / (1 << (BITS-1)), edges)

def tile(base, parents):
    """Affine byte map from four address bits to 16 exact angle-word rows."""
    out=np.tile(base,(16,1))
    for k,parent in enumerate(parents):
        b=((np.arange(16)>>k)&1).astype(bool)
        out[b] ^= base ^ parent
    return out

def candidates(pair,edges,residual,rng,count):
    ws,_,F,tags=pool(pair,edges,residual,20,110)
    FE=F@residual
    diag=np.sum(FE*F,axis=1)
    merit=np.maximum(diag,0.)**2 + .25*np.sum(FE*FE,axis=1)
    sort=np.argsort(-merit,kind='stable')
    sparse=sort[~np.isin(tags[sort],['eigenray:20','eigenray:76'])][:68]
    broad=sort[:85]
    zeros=np.zeros(ws.shape[1],dtype=np.int64)
    for k in range(count):
        family='sparse' if k%2==0 else 'broad'
        batch=sparse if family=='sparse' else broad
        # Mix e0-centered and residual-centered codebooks. A mild rank prior
        # explores several leading residual neighborhoods without random angles.
        pp=None if k%6>=3 else np.exp(-np.arange(len(batch))/20.)
        if pp is not None:pp/=pp.sum()
        ids=rng.choice(batch,4,replace=False,p=pp)
        base=zeros if k%4<2 else ws[batch[rng.integers(10)]]
        a=tile(base,ws[ids])
        yield a, dict(family=family,trial=k,center='identity' if k%4<2 else 'residual',generator_trials=ids.tolist())

def span_eval(t,pair,u,w,e,edges,table,shortlist,tiles,price,group,cap):
    start=pair.n+group*w.shape[1]
    end=start+w.shape[1]
    assert w.shape[1]>=16
    begin=(start+15)//16*16
    assert begin+16<=end
    good=[]
    for block,meta in tiles:
        new_u=u[group].copy()
        new_u[begin-start:begin-start+16]=decode(block,edges)
        FF=pair.feature(new_u)
        val,ww,xx=recv(e,FF,w.shape[2])
        good.append((val,block,meta,new_u,ww,xx))
    tests=[]
    for val,block,meta,nu,nw,nx in sorted(good,key=lambda z:-z[0])[:shortlist]:
        table[begin:begin+16]=block
        terms=price(table)
        table[begin:begin+16]=0
        record=dict(**meta,start_address=begin,unique_words=len(np.unique(block,axis=0)),
                     gain_squared_Ha=val, price=terms, admitted=terms['proxy_lambda52']<=cap)
        tests.append(record)
        if record['admitted']:
            return (block,nu,nw,nx,record), tests
    return None,tests

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('seed',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--trials',type=int,default=128);p.add_argument('--shortlist',type=int,default=16)
    p.add_argument('--groups',type=int,default=1);p.add_argument('--seed-value',type=int,default=2701)
    p.add_argument('--sweeps',type=int,default=4)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert sha(a.seed)==SHA
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));edges=d['tree_edges'];assert int(d['bits'])==BITS
    u,w,arr=prior(d,a.groups,edges)
    rng=np.random.default_rng(a.seed_value)
    R=len(d['w'])
    zero_ctrl=train(t,pair,u.copy(),w.copy(),a.sweeps)[2]
    shapes=[]
    for group in range(R,R+a.groups):
        X=w.transpose(0,2,1)@pair.feature(u)
        rr=X.reshape(-1,len(t)); e=t-rr.T@rr
        price=Price(arr,w.shape)
        picked, offer=span_eval(t,pair,u,w,e,edges,arr,a.shortlist,
                                candidates(pair,edges,e,rng,a.trials),price,group,CAP)
        shapes.append(dict(group=group, offers=offer, initial=price(arr)))
        if picked is None:break
        block,nu,nw,nx,rec=picked
        start=rec['start_address'];arr[start:start+16]=block
        w[group]=nw;u[group]=nu
        shapes[-1]['selected']=rec
        print('accepted',json.dumps(rec),flush=True)
    w,e,trace=train(t,pair,u,w,a.sweeps)
    got=word_e2(w,u,arr,edges,BITS)
    assert abs(got-trace[-1])<2.e-8
    np.testing.assert_array_equal(arr[:len(d['actual'])],d['actual'])
    np.testing.assert_allclose(decode(arr[pair.n:],edges).reshape(u.shape),u,rtol=0.,atol=5.e-13)
    # Use the same fixed zero-guide compiler as the emitter.
    price=Price(np.pad(d['actual'],((0,len(arr)-len(d['actual'])),(0,0))),w.shape)
    outcard=price(arr)
    path=a.out/'tiles.npz'
    np.savez_compressed(path,u=u,w=w,bits=np.array(BITS),tree_edges=edges,actual=arr,
                        words=arr[pair.n:].reshape(len(w),w.shape[1],-1))
    rec=dict(seed_sha256=SHA, s14_sha256=sha(a.s14), candidate_sha256=sha(path), shape=w.shape,
             scope=__doc__, N_trials_per_group=a.trials, rng=a.seed_value, groups=shapes, matched_work_refit=zero_ctrl,
             E2_Ha=got, trace=trace, price=outcard, span_floor_Ha=global_projection_floor(t,pair.feature(u)))
    (a.out/'receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
    print('result',got,zero_ctrl[-1],rec['span_floor_Ha'],outcard,flush=True)

if __name__=='__main__':main()
