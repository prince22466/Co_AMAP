"""Exploit exact low-word-cost symmetric orbital clique bases on fixed FeMoCo."""
import argparse
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target, quantize
from teacher_union import global_projection_floor, word_e2
from residual_append import SHA, BITS, CAP, Price, prior, recv, train, sha

def local_cost(A, ids, c):
    z=A[np.ix_(ids,ids)]
    ev=np.linalg.eigvalsh(z)[-c:]
    return np.square(np.maximum(ev,0.)).sum()

def subsets(e, pair, limit, beam, c):
    n=pair.n
    I=np.zeros((n,n),dtype=int);I[pair.i,pair.j]=np.arange(len(pair.i));I[pair.j,pair.i]=np.arange(len(pair.i))
    def target(S):
        s=np.asarray(S)
        rows=I[np.ix_(s,s)][np.tril_indices(len(S))]
        # e0 remains as a dormant row where a clique has unused addresses.
        if 0 not in S: rows=np.r_[rows,I[0,0]]
        return local_cost(e,rows,c)
    pivot=sorted(((target((i,j)),i,j) for i in range(n) for j in range(i+1,n)),reverse=True)[:beam]
    active=[(i,j) for _,i,j in pivot]
    levels={}
    for k in range(3,limit+1):
        pool=set(tuple(sorted(S+(j,))) for S in active for j in range(n) if j not in S)
        best=sorted(((target(s),s) for s in pool),key=lambda p:(-p[0],p[1]))[:beam]
        levels[k]=best
        active=[s for _,s in best]
    return levels

def family(pair, s, sign_mode, order):
    eye=np.eye(pair.n)
    if order=='lex':
        ids=list(combinations(s,2))
        spec=[(i,i) for i in s]+ids
    else:
        spec=[(i,j) for i in s for j in s if j>=i]
    rows=[]
    for a,b in spec:
        if a==b: rows.append(eye[a]);continue
        sign=1 if sign_mode==0 else -1 if sign_mode==1 else (-1)**(a+b)
        rows.append((eye[a]+sign*eye[b])/np.sqrt(2.))
    return np.asarray(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('seed',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--beam',type=int,default=10);p.add_argument('--sweeps',type=int,default=4)
    p.add_argument('--limits',nargs='+',type=int,default=[5,6,7])
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert sha(a.seed)==SHA
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));edges=d['tree_edges'];assert int(d['bits'])==BITS
    u,w,arr=prior(d,1,edges)
    R,B,C=d['w'].shape
    zero_ctrl=train(t,pair,u.copy(),w.copy(),a.sweeps)[2]
    X=w.transpose(0,2,1)@pair.feature(u)
    xx=X.reshape(-1,len(t)); e=t-xx.T@xx
    sets=subsets(e,pair,max(a.limits),a.beam,C)
    initial_price = Price(arr,w.shape)
    base=initial_price(arr)
    fixed_words=arr.copy()
    price_trials=[]
    results={}
    for k in a.limits:
        chosen=None
        for expected,S in sets[k]:
            if chosen is not None:break
            opts=[]
            for sign in (0,1,2):
                for order in ('lex','interleaved'):
                    new=family(pair,S,sign,order)
                    words,actual=quantize(new,edges,BITS)
                    np.testing.assert_allclose(new,actual,atol=5.e-13,rtol=0.)
                    for rev in (0,1):
                        keep=words[::1-2*rev]
                        v=actual[::1-2*rev]
                        # Aligned as close as possible to a selector boundary;
                        # also try vanilla first-address layout with same rows.
                        for offset in sorted(set((0,min(B-len(keep),(-len(d['actual']))%16)))):
                            start=len(d['actual'])+offset
                            arr[start:start+len(keep)]=keep
                            res=initial_price(arr)
                            rec=dict(clique=list(S),prior_gain_squared_Ha=expected,sign=sign,order=order,
                                     reversed=bool(rev),new_addresses=list(range(start,start+len(keep))),
                                     angle_T_pass=res['angle_T_pass'],bill=res['proxy_lambda52'],
                                     admitted=res['proxy_lambda52']<=CAP)
                            price_trials.append(rec)
                            if rec['admitted']:
                                opts.append((res['proxy_lambda52'],rec,res,v,arr.copy()))
                            arr[start:start+len(keep)]=0
            if opts:chosen=min(opts,key=lambda x:x[0])
        if chosen is None:
            print('not admitted',k,flush=True)
            continue
        _,rec,card,v,tab=chosen
        unf=u.copy();ww=w.copy()
        q0=rec['new_addresses'][0]-len(d['actual'])
        unf[R,q0:q0+len(v)]=v
        val,ww[R],_=recv(e,pair.feature(unf[R]),C)
        assert abs(val-rec['prior_gain_squared_Ha'])<5.e-13
        ww,er,trace=train(t,pair,unf,ww,a.sweeps)
        result=word_e2(ww,unf,tab,edges,BITS)
        assert abs(result-trace[-1])<2.e-8
        np.testing.assert_array_equal(tab[:len(d['actual'])],d['actual'])
        nn=pair.n
        dec=reconstruct_u_vectors(tab[nn:]/16,edges).reshape(unf.shape)
        np.testing.assert_allclose(dec,unf,rtol=0.,atol=5.e-13)
        path=a.out/f'clique{k}.npz'
        np.savez_compressed(path,u=unf,w=ww,tree_edges=edges,bits=np.array(BITS),actual=tab,
                            words=tab[nn:].reshape(R+1,B,-1))
        item=dict(choice=rec,E2_Ha=result,price=card,trace=trace,archive_sha256=sha(path),
                  span_floor_Ha=global_projection_floor(t,pair.feature(unf)))
        results[str(k)]=item
        print('result',k,result,zero_ctrl[-1],rec,item['span_floor_Ha'],flush=True)
    (a.out/'receipt.json').write_text(json.dumps(dict(seed_sha256=SHA,s14_sha256=sha(a.s14),scope=__doc__,
        initial_price=base,work_control=zero_ctrl,results=results,price_trials=price_trials),indent=2)+'\n')

if __name__=='__main__':main()
