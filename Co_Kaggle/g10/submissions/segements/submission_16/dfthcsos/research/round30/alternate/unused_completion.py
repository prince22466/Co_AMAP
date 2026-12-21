"""Reprice physically unchanged fixed FeMoCo rays with alternate unreachable-angle completions."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from dfthcsos.verify import load_inputs,evaluate_words
from asym_precision import (decode,sha,N,S14_PIN,BITS,J,Pricing,emit)
from residual_precision import FixedBasis

def dead_angles(words,edges):
    flags=np.zeros_like(words,dtype=bool)
    live=np.zeros((len(words),len(edges)+1),dtype=bool)
    live[:,0]=True
    mod=1<<(BITS-1)
    for k,(p,c) in enumerate(edges):
        assert not live[:,c].any()
        x=live[:,p].copy()
        flags[:,k]=~x
        th=words[:,k]
        live[:,c]=x&(th%mod!=0)
        live[:,p]=x&((th+mod//2)%mod!=0)
    return flags

def complete(words,mask,how):
    y=words.copy()
    if how=='identity':
        return y
    if how=='zero':
        y[mask]=0
    elif how in ('carry','reverse','nearest','bank-nearest'):
        depth=y.shape[1]
        for j in range(J):
            for i in range(len(y)):
                k=np.arange(j,depth,J);live=k[~mask[i,k]]
                if how in ('carry','reverse'):
                    it=k if how=='carry' else k[::-1]
                    x=0
                    for a in it:
                        if mask[i,a]:y[i,a]=x
                        else:x=y[i,a]
                else:
                    for a in k[mask[i,k]]:
                        if not len(live):
                            y[i,a]=0
                        else:
                            admit=np.argmin(abs(a-live)+((live//J)%2)*.01) if how=='bank-nearest' else np.argmin(abs(a-live))
                            y[i,a]=y[i,live[admit]]
    elif how.startswith('separable-'):
        l=int(how.removeprefix('separable-'))
        address=N+np.arange(len(y))
        hi=address>>l;lo=address%(1<<l)
        L=1<<l;H=1+int(hi.max())
        bits=np.arange(BITS)
        data=((y[...,None]>>bits)&1).astype(int).reshape(len(y),-1)
        active=np.repeat(~mask,BITS,axis=1)
        a=np.zeros((L,data.shape[-1]),dtype=int)
        b=np.zeros((H,data.shape[-1]),dtype=int)
        count_a=np.zeros_like(a);count_b=np.zeros_like(b)
        np.add.at(count_a,lo,active);np.add.at(count_b,hi,active)
        for sweep in range(5):
            n=np.zeros_like(a)
            np.add.at(n,lo,(data^b[hi])*active)
            a=(2*n>count_a).astype(int)
            n=np.zeros_like(b)
            np.add.at(n,hi,(data^a[lo])*active)
            b=(2*n>count_b).astype(int)
        fill=(a[lo]^b[hi]).reshape(*y.shape,BITS)@(1<<bits)
        y[mask]=fill[mask]
    else:raise ValueError(how)
    assert np.array_equal(y[~mask],words[~mask])
    return y

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('out',type=Path)
    p.add_argument('archives',nargs='+',type=Path)
    p.add_argument('--advanced',nargs='*',default=[],help='Archive basename(s) for matched advanced-basis exact emission.')
    a=p.parse_args()
    assert sha(a.s14)==S14_PIN
    a.out.mkdir(parents=True,exist_ok=False)
    ref=load_inputs(a.s14)
    out={}
    for path in a.archives:
        d0=dict(np.load(path,allow_pickle=False));D=d0.copy()
        A=D['actual'];e=D['tree_edges'];sh=D['w'].shape
        assert int(D['bits'])==BITS
        mask=dead_angles(A[N:],e)
        origin=decode(A,e,BITS)
        pr=Pricing(A,sh)
        modes=['identity','zero','carry','reverse','nearest','bank-nearest','separable-4','separable-5','separable-6','separable-7']
        arms=[];tables={}
        for label in modes:
            tab=A.copy();tab[N:]=complete(A[N:],mask,label)
            assert np.max(abs(decode(tab,e,BITS)-origin))<4.e-15
            card=pr.table(tab)
            tables[label]=tab
            arms.append(dict(completion=label,cells_changed=int((tab!=A).sum()),stat=card))
        arms.sort(key=lambda x:x['stat']['proxy_lambda52'])
        rec=dict(anchor_sha256=sha(path),n_dead_cells=int(mask.sum()),shape=sh,arms=arms)
        print(path.name,'static',[(x['completion'],x['stat']['angle_T_pass']) for x in arms],flush=True)
        if path.stem in a.advanced:
            U=D['u'];W=D['w']
            inp=load_inputs(dict(U=U,W=W,H2_I=W.sum(axis=1),H1_I=ref.params['H1_I'],
                                 Hsym_lower=ref.params['Hsym_lower']))
            # Compare identical optimization on unchanged and the best two
            # static fills rather than treating a reoptimized basis as geometry.
            r=[]
            for key in dict.fromkeys(['identity']+[x['completion'] for x in arms[:2]]):
                tab=tables[key]
                adv=FixedBasis(tab,sh,3)
                fee=adv.table(tab)
                e2=evaluate_words(inp,tab,e,BITS)['error_2']
                r.append((fee['proxy_lambda52'],key,e2,fee,adv))
                print(path.name,key,'advanced',fee['angle_T_pass'],'E2',e2,flush=True)
            assert np.ptp([r0[2] for r0 in r])<2.e-8
            i=min(range(len(r)),key=lambda i:r[i][0])
            metric,key,e2,fee,adv=r[i]
            exact=adv.emit(tables[key],fee,a.out/f'exact-{path.stem}',inp)
            rec['advanced']=[dict(completion=k,E2_Ha=e2,plan=f) for _,k,e2,f,_ in r]
            rec['emitted_completion']=key
            rec['exact_lookup']=exact
        out[path.stem]=rec
        (a.out/'receipt.json').write_text(json.dumps(dict(s14_sha256=S14_PIN,cases=out),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
