"""Reinvest exact inactive-angle savings without discarding any prior molecular span."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from scipy.linalg import norm
from quantized_pursuit import read_target,fit_block
from dfthcsos.verify import load_inputs,evaluate_words
from asym_precision import (decode,sha,S14_PIN,DENSE_PIN,at_precision,N,BITS,J,FINAL,Pricing,emit)
from pair_support import evaluate
from canon_growth import true_chart,support_energy
from unused_completion import dead_angles,complete

def vector_nearest(words,mask):
    length=words.shape[1];batches=(length+J-1)//J
    pad=batches*J-length
    y=np.pad(words,((0,0),(0,pad))).reshape(len(words),batches,J)
    z=np.pad(mask,((0,0),(0,pad)),constant_values=True).reshape(len(words),batches,J)
    axis=np.arange(batches)[None,:,None]
    left=np.maximum.accumulate(np.where(~z,axis,-100),axis=1)
    right=np.minimum.accumulate(np.where(~z,axis,100)[:,::-1],axis=1)[:,::-1]
    ix=np.where(axis-left<=right-axis,left,right)
    a=np.take_along_axis(y,np.clip(ix,0,batches-1),axis=1)
    yout=np.where(z,np.where(abs(ix)<100,a,0),y)
    return yout.reshape(len(words),-1)[:,:length]

def duplicates(raw,edges,weights):
    R,B,C=weights.shape
    u=decode(raw[N:],edges,BITS)
    assert np.all((abs(u)>2.e-15).sum(axis=1)==1)
    axes=np.argmax(abs(u),axis=1).reshape(R,B)
    movable=np.ones((R,B),dtype=bool)
    ww=weights.copy()
    for i,rs in enumerate(axes):
        _,a,x=np.unique(rs,return_index=True,return_inverse=True)
        a=np.asarray(a).ravel()
        b=a[np.asarray(x).ravel()]
        movable[i,a]=False
        ww[i].fill(0.)
        np.add.at(ww[i],b,weights[i])
    return movable.ravel(),ww

def reinvest(T,base,dense,w,e,pair,attempts):
    R,B,C=w.shape
    pr=Pricing(base,w.shape)
    tab=base.copy()
    movable,trans=duplicates(base,e,w)
    def priced(raw):
        p=raw.copy()
        p[N:]=vector_nearest(raw[N:],dead_angles(raw[N:],e))
        return p,pr.table(p)
    hold,card=priced(base)
    assert np.array_equal(hold[N:],complete(base[N:],dead_angles(base[N:],e),'nearest'))
    # Reports matched baseline price under this identical semantically
    # invariant nearest-live completion.
    start=card
    row=np.einsum('ij,ij->i',T,T)
    row[pair.i==pair.j]*=.18
    curr=support_energy(true_chart(T,tab[N:],e,pair,w.shape),row)
    refs=[at_precision(dense,q) for q in (3,4,5)]
    used=set()
    tr=[]
    for step in range(attempts):
        _,amp=decode(tab[N:],e,BITS,live=True)
        opts=[]
        for i in range(len(e)):
            if i in used:continue
            for q,ref in enumerate(refs,start=3):
                col=tab[N:,i].copy()
                rr=ref[:,i]
                change=(amp[:,i]>1.e-14)&(rr%(1<<(BITS-2))!=0)&movable
                if change.sum()<2:continue
                col[change]=rr[change]
                nw=tab.copy();nw[N:,i]=col
                score=support_energy(true_chart(T,nw[N:],e,pair,w.shape),row)
                if score>curr+1.e-12:opts.append((score,i,q,nw))
        opts.sort(key=lambda i:-i[0])
        best=None
        for z,i,q,t in opts[:18]:
            comp,c=priced(t)
            if c['proxy_lambda52']>FINAL:continue
            v=(z-curr)/(1.+.037*max(0,c['angle_T_pass']-card['angle_T_pass']))
            if best is None or v>best[0]:best=v,z,i,q,t,comp,c
        if best is None:break
        _,curr,i,q,nt,comp,card=best
        tr.append(dict(i=i,q=q,exact_T=card['angle_T_pass'],merit=curr,n_changed=int((nt!=tab).sum())))
        used.add(i);tab=nt
        print('reinvest',step,tr[-1],flush=True)
    table,card=priced(tab)
    v=decode(table[N:],e,BITS)
    np.testing.assert_allclose(decode(tab[N:],e,BITS),v,atol=4.e-15,rtol=0.)
    np.testing.assert_allclose(decode(base[N:],e,BITS)[~movable],v[~movable],atol=4.e-15,rtol=0.)
    return hold,start,table,card,trans,tr

def warm(T,pair,e,tab,w,sweeps,order):
    R,B,C=w.shape
    u=decode(tab[N:],e,BITS).reshape(R,B,N)
    F=pair.feature(u)
    X=w.transpose(0,2,1)@F
    residual=T.copy()
    for x in X:residual-=x.T@x
    hist=[float(norm(residual))]
    coeff=w.copy()
    for k in range(sweeps):
        for i in order if k%2==0 else order[::-1]:
            residual+=X[i].T@X[i]
            _,coeff[i],t=fit_block(residual,F[i],C)
            X[i].fill(0.);X[i,:len(t)]=t
            residual-=X[i].T@X[i]
        hist.append(float(norm(residual)))
        assert hist[-1]<=hist[-2]+5.e-13
    return u,coeff,hist

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('dense',type=Path)
    p.add_argument('axial',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--attempts',type=int,default=34)
    p.add_argument('--sweeps',type=int,default=3)
    a=p.parse_args()
    assert [sha(a.s14),sha(a.dense)]==[S14_PIN,DENSE_PIN]
    a.out.mkdir(parents=True,exist_ok=False)
    T,pair,_=read_target(a.s14);ref=load_inputs(a.s14)
    d=np.load(a.dense);b=np.load(a.axial)
    e=b['tree_edges'];assert np.array_equal(e,d['tree_edges'])
    A=b['actual'];W=b['w'];dense=d['actual'][N:]
    base,basepx,alt,altpx,weights,tr=reinvest(T,A,dense,W,e,pair,a.attempts)
    order=sorted(range(len(W)),key=lambda i:-norm(W[i]))
    rec=dict(s14_sha256=S14_PIN,dense_sha256=DENSE_PIN,axial_sha256=sha(a.axial),
             shape=W.shape,sweeps=a.sweeps,trace=tr,arms=[])
    for label,tab,px in (('base',base,basepx),('reinvest',alt,altpx)):
        u,w,hist=warm(T,pair,e,tab,weights,a.sweeps,order)
        src=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=ref.params['H1_I'],
                             Hsym_lower=ref.params['Hsym_lower']))
        xx=evaluate_words(src,tab,e,BITS)
        raw={k:bool(v) if isinstance(v,(bool,np.bool_)) else float(v) if np.isfinite(v) else None for k,v in xx.items()}
        assert abs(raw['error_2']-hist[-1])<2.e-8
        arc=dict(u=u,w=w,bits=np.array(BITS),actual=tab,tree_edges=e,
                 H1_I=ref.params['H1_I'],Hsym_lower=ref.params['Hsym_lower'])
        path=a.out/(label+'.npz');np.savez_compressed(path,**arc)
        item=dict(arm=label,plan=px,metrics=raw,E2_trace=hist,chart_sha256=sha(path),
                  structural=evaluate(T,pair,e,tab[N:],None,W.shape))
        rec['arms'].append(item)
        (a.out/'receipt.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
        print(label,hist,px['angle_T_pass'],flush=True)
        if label=='reinvest':
            item['exact_lookup']=emit(arc,px,a.out/'exact-reinvest')
            (a.out/'receipt.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    assert abs(rec['arms'][0]['E2_trace'][0]-rec['arms'][1]['E2_trace'][0])<2.e-12

if __name__=='__main__':main()
