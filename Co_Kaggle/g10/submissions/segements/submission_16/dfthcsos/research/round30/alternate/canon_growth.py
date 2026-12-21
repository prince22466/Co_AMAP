"""Grow support of a canonical axial FeMoCo chart using genuinely mixed physical angle edges."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from dfthcsos.verify import load_inputs,evaluate_words
from quantized_pursuit import read_target,quantize
from asym_precision import (decode,at_precision,sha,S14_PIN,DENSE_PIN,COMPACT_PIN,
                            N,BITS,FINAL,Pricing,fit,emit)
from pair_support import evaluate,tree_support

def true_chart(T,table,edges,pair,shape):
    """Actual attainable pair row support per group, before coefficient fitting."""
    pp=tree_support(table,edges,BITS)
    a=pp.reshape((*shape[:2],N)).astype(np.float32)
    b=a.transpose(0,2,1)@a
    return b[:,pair.i,pair.j]>0

def support_energy(P,weights):
    # A packed feature present in many groups does not earn linear copies.
    return float(np.sqrt(P.sum(axis=0))@weights)

def improve(T,pair,A,H,edges,shape,selector='support',max_moves=24):
    pp=Pricing(A,shape)
    table=A.copy();card=pp.table(A)
    h=H.copy()
    weight=np.einsum('ij,ij->i',T,T)
    # Diagonals are already largely saturated by the axial base. Rebalancing
    # their weight avoids rewarding the movement of a well-covered pure axis.
    weight[pair.i==pair.j]*=.18
    refs=[at_precision(H,q) for q in (3,4,5)]
    local=true_chart(T,table[N:],edges,pair,shape)
    score=support_energy(local,weight)
    used=set()
    tr=[]
    for step in range(max_moves):
        signs,amps=decode(table[N:],edges,BITS,live=True)
        choices=[]
        for i in range(len(edges)):
            if i in used:continue
            for j,off in enumerate(refs):
                col=table[N:,i].copy()
                ov=off[:,i]
                # Admit only a true split of nonzero current parent mass.
                # Zeroing dead plane entries does not create physical rays.
                live=(amps[:,i]>1.e-14)&(ov%(1<<(BITS-2))!=0)
                if live.sum()<2:continue
                col[live]=ov[live]
                new=table.copy()
                new[N:,i]=col
                loc=true_chart(T,new[N:],edges,pair,shape)
                z=support_energy(loc,weight)
                ang_gain=float(np.sum(amps[:,i]*(np.cos((H[:,i]-2*col)*np.pi/32.)-
                                      np.cos((H[:,i]-2*table[N:,i])*np.pi/32.))))
                v=z-score if selector=='support' else ang_gain
                if v<=1.e-12:continue
                choices.append((v,z,ang_gain,i,j+3,col))
        choices.sort(key=lambda i:-i[0])
        best=None
        for merit,z,ag,i,q,co in choices[:36]:
            new,charge=pp.replace(table,card,i,co)
            if charge['proxy_lambda52']>FINAL:continue
            fees=max(0,charge['angle_T_pass']-card['angle_T_pass'])
            key=merit/(1.+fees*.033)
            if best is None or key>best[0]:
                best=key,z,ag,new,charge,i,q,fees
        if best is None:
            break
        _,z,ag,tab,c,i,q,fees=best
        moved=int((tab!=table).sum())
        tr.append(dict(support_merit_before=score,support_merit_after=z,angular_merit_change=ag,
                        edge=i,q=q,exact_T=c['angle_T_pass'],incremental_T=c['angle_T_pass']-card['angle_T_pass'],
                        word_cells_moved=moved))
        score=z
        table=tab;card=c;used.add(i)
        print(selector,step,i,q,moved,score,card['angle_T_pass'],flush=True)
    return table,card,tr

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('dense',type=Path)
    p.add_argument('anchor',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--sweeps',type=int,default=5)
    p.add_argument('--moves',type=int,default=24)
    p.add_argument('--arms',nargs='+',default=['base','support','angular'])
    p.add_argument('--emit',nargs='*',default=['support'])
    a=p.parse_args()
    assert [sha(a.s14),sha(a.dense),sha(a.anchor)]==[S14_PIN,DENSE_PIN,COMPACT_PIN]
    a.out.mkdir(parents=True,exist_ok=False)
    t,pair,_=read_target(a.s14);ref=load_inputs(a.s14)
    dd=np.load(a.dense);bb=np.load(a.anchor)
    edges=dd['tree_edges'];assert np.array_equal(edges,bb['tree_edges'])
    dense=dd['actual'][N:];base=bb['actual'].copy();w=dd['w'];shape=w.shape
    # Equivalent molecular rays compared with the literal uniform q2 array.
    # Canonical encoding discards angles on branches whose amplitude is zero.
    ray=np.argmax(abs(decode(at_precision(dense,2),edges,BITS)),axis=1)
    base[N:]=quantize(np.eye(N)[ray],edges,BITS)[0]
    assert np.array_equal(tree_support(base[N:],edges,BITS),np.eye(N,dtype=bool)[ray])
    rec=dict(s14_sha256=S14_PIN,teacher_sha256=DENSE_PIN,anchor_sha256=COMPACT_PIN,shape=shape,
             sweeps=a.sweeps,max_moves=a.moves,results=[])
    for arm in a.arms:
        if arm=='base':
            tab=base;card=Pricing(base,shape).table(base);tr=[]
        else:
            tab,card,tr=improve(t,pair,base,dense,edges,shape,arm,a.moves)
        u,wc,errors,floor=fit(t,pair,tab,edges,w,a.sweeps)
        f=dict(U=u,W=wc,H2_I=wc.sum(axis=1),H1_I=ref.params['H1_I'],Hsym_lower=ref.params['Hsym_lower'])
        raw=evaluate_words(load_inputs(f),tab,edges,BITS)
        metrics={k:bool(v) if isinstance(v,(bool,np.bool_)) else float(v) if np.isfinite(v) else None for k,v in raw.items()}
        assert abs(metrics['error_2']-errors[-1])<2.e-8
        path=a.out/(arm+'.npz')
        archive=dict(u=u,w=wc,tree_edges=edges,bits=np.array(BITS),actual=tab,
                     H1_I=f['H1_I'],Hsym_lower=f['Hsym_lower'])
        np.savez_compressed(path,**archive)
        item=dict(arm=arm,plan=card,metrics=metrics,chart_sha256=sha(path),trace=tr,chemistry_trace=errors,
                  relaxed_union_floor_Ha=floor,word_changes_vs_base=int((tab!=base).sum()),
                  witness=evaluate(t,pair,edges,tab[N:],None,shape))
        rec['results'].append(item)
        (a.out/'receipt.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
        print(arm,'DONE',errors[-1],floor,card['angle_T_pass'],card['proxy_lambda52'],flush=True)
        if arm in a.emit:
            item['exact_lookup']=emit(archive,card,a.out/f'exact-{arm}')
            (a.out/'receipt.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
