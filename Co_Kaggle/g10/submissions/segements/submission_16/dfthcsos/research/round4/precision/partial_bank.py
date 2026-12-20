"""Diagnostic local FeMoCo b10 refinement on a frozen eight-plane word table."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from angle_screen import Problem
from compact_refine import State
from banked_anf import anf_coefficients
from compact_qrom import bit_table
from dfthcsos.verify import evaluate_words,passes_accuracy
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas

def main(src, receipt, out):
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    if digest!='032659d6cb030e89f1fc0c37c07734fb0281fd3068dfbf7bfb500ecf0a098fe2':
        raise ValueError("This diagnostic is pinned to the exact round-four parent")
    p=Problem(src)
    edges=p.data['tree_edges']
    full=p.data['angle_words'].copy()
    n,bits,step=p.n,10,np.pi/512
    group=np.arange(4096).reshape(32,2,64)
    w=full[n:]
    state=State(p,edges,w.copy(),bits)
    history=json.loads(receipt.read_text())
    known=next(x['pairs'] for x in history if x.get('candidate_sha256')==digest)
    assert len(known)==8
    used={x for i,j,_ in known for x in (i,j)}
    chosen=[]
    pad=((n,4096-n-len(w)),(0,0))
    valid=(group>=n)&(group<n+len(w))
    for stage in range(12):
        grad,curv=state.grad()
        gs,cs,words=(np.pad(z,pad) for z in (grad,curv,state.words))
        words[:n]=full[:n]

        def propose(i,j):
            current=np.logical_xor.reduce(((words[:,i]^words[:,j])&1)[group].astype(bool),axis=0)
            arg=words[:,[i,j]][group]
            one=gs[:,[i,j]][group]*step
            two=cs[:,[i,j]][group]*step**2
            plus,minus=(arg+1)%1024,(arg-1)%1024
            def admissible(a):
                return (a<256)|(a>=768)
            moves=np.stack((np.where(admissible(plus),two+one,np.inf),
                            np.where(admissible(minus),two-one,np.inf)),axis=-1)
            moves=np.where(valid[...,None,None],moves,np.inf)
            stack=moves.transpose(1,2,0,3,4).reshape(2,64,128)
            best=np.argmin(stack,axis=-1)
            v=np.take_along_axis(stack,best[...,None],axis=-1)[...,0]
            target=(np.sum(v*~current,axis=1)<np.sum(v*current,axis=1))[:,None]
            change=current!=target
            yy,xx=np.nonzero(change)
            b=best[change]
            return float(v[change].sum()),group[b//4,yy,xx]-n,np.where((b%4)//2,j,i),np.where(b%2,-1,1),(i,j)

        options=[propose(i,i+5) for i in range(w.shape[1]-5) if i not in used and i+5 not in used]
        for _,rows,cols,signs,pair in sorted((a for a in options if len(a[1])),key=lambda a:a[0])[:5]:
            assert len(set(rows))==len(rows) and min(rows)>=0
            change,trial=state.trial(rows,cols,signs)
            if change>=0 or state.cost2+change>=.019999999**2:
                continue
            state.apply(trial,change)
            used.update(pair)
            chosen.append(pair)
            print(json.dumps({"stage":stage,"pair":pair,"moves":len(rows),"e2":state.cost2**.5}),flush=True)
            break
        else:
            break
    full[n:]=state.words
    assert len(chosen)==12 and not np.any(((full>>9)^(full>>8))&1)
    deltas=batch_deltas(full,5)
    for i,j,h in known:
        np.testing.assert_array_equal(deltas[j//5,:,j%5]&1,np.isin(np.arange(len(full))//64,h))
    for i,j in chosen:
        f=anf_coefficients(bit_table(deltas[j//5],bits)).reshape(64,64,50)
        assert not f[62:,1:,(j%5)*10].any()
    metrics=evaluate_words(p.inputs,full,edges,bits)
    assert passes_accuracy(metrics)
    result=p.data|dict(U=p.vectors(state.words,edges,bits).reshape(p.w.shape[:2]+(n,)),angle_words=full)
    with out.open("xb") as h:
        np.savez_compressed(h,**result)
    print(json.dumps({"source_sha256":digest,"output_sha256":hashlib.sha256(out.read_bytes()).hexdigest(),
                      "pairs":chosen,"metrics":metrics,"projected_score":metrics["lambda_eff"]*54564*681,
                      "verified_circuit":False}),flush=True)

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
