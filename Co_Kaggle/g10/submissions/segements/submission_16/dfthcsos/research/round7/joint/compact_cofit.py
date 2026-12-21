"""FeMoCo diagnostic: high-only low-bit lookup lanes locked during native fitting."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from dfthcsos.verify import load_inputs,evaluate_words,passes_accuracy
from dfthcsos.scoreinfra.dfthc_math import build_h1_prime,reconstruct_x
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from quantized_pursuit import read_target,fit_block,quantize
from compact_integer import chart,exact_loss,group_value_gradient
from angle_gauge import gauge_words
from prefix_dfs import build_cached_prefix

J,L=7,6

def admissible(x,bits):
    return (((x>>(bits-1))^(x>>(bits-2)))&1)==0

def first_words(u,w,edges,bits):
    n=u.shape[-1]
    d=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                       Hsym_lower=np.zeros(n*(n+1)//2)))
    h=build_h1_prime(d.ref["h1_thc"],d.S,d.beta_1,d.ref["electrons"],d.W,
                     reconstruct_x(u,w))
    _,v=np.linalg.eigh(h)
    word,_=quantize(v.T,edges,bits)
    return d,gauge_words(word,edges,bits)[0]

def choose_flip(a,g,c,i,j,bits):
    cols=np.array([i,j]); signs=np.array([-1,1])
    proposed=(a[:,cols,None]+signs)%(1<<bits)
    score=np.where(admissible(proposed,bits),c[:,cols,None]+g[:,cols,None]*signs,np.inf)
    score=score.reshape(len(a),4)
    k=score.argmin(axis=1)
    return score[np.arange(len(a)),k],cols[k//2],signs[k%2]

def cost_rank(words,grad,curv,i,j,bits):
    p,cols,step=choose_flip(words,grad,curv,i,j,bits)
    a=np.arange(len(words))>>L
    v=(words[:,i]^words[:,j])&1
    count=(len(words)+63)//64
    cost_if_zero=np.bincount(a,weights=p*v,minlength=count)
    cost_if_one=np.bincount(a,weights=p*(1-v),minlength=count)
    h=cost_if_one<cost_if_zero
    if len(words)%64: h[-1]=False
    change=np.flatnonzero(v!=h[a])
    return p[change].sum(),change,cols[change],step[change],h

def project(old,new,locks,rows,bits):
    nw=np.where(admissible(new,bits),new,old)
    for i,j,h in locks:
        bad=((nw[:,i]^nw[:,j])&1)!=h[rows>>L]
        nw[bad,i]=old[bad,i];nw[bad,j]=old[bad,j]
    return nw

def constrained_polish(t,pair,e,bits,words,w,locks,sweeps):
    r,b,_=w.shape
    unit=np.pi/(1<<(bits-1)); m=1<<bits
    words=words.copy();w=w.copy()
    u,_=chart(words.reshape(-1,75)*unit,e,pair.n);u=u.reshape(r,b,-1)
    res=t.copy()
    x=w.transpose(0,2,1)@pair.feature(u)
    for a in x: res-=a.T@a
    trace=[float(np.linalg.norm(res))]
    for s in range(sweeps):
        for k in range(r):
            address=pair.n+k*b+np.arange(b)
            res+=x[k].T@x[k]
            gain,nw,nx=fit_block(res,pair.feature(u[k]),w.shape[2])
            bw,bu=words[k],u[k]
            _,g=group_value_gradient(bw*unit,pair,e,nw,res)
            a=np.arange(b);i=np.argmax(np.abs(g),axis=1)
            p=np.zeros_like(bw);p[a,i]=-np.sign(g[a,i]).astype(np.int64)
            mx=np.unravel_index(np.argmax(np.abs(g)),g.shape)
            q=np.zeros_like(bw);q[mx]=-int(np.sign(g[mx]))
            gg=max(1e-30,np.max(np.abs(g)))
            control=[p,q]+[np.rint(-g*f/gg).astype(np.int64) for f in (1,2,4,8)]
            for delta in control:
                ww=project(words[k],(words[k]+delta)%m,locks,address,bits)
                if np.array_equal(ww,words[k]):continue
                vv,_=chart(ww*unit,e,pair.n)
                v,new_w,new_x=fit_block(res,pair.feature(vv),w.shape[2])
                if v>gain+1e-12: gain,nw,nx,bw,bu=v,new_w,new_x,ww,vv
            old=2*np.sum((x[k]@res)*x[k])-np.square(x[k]@x[k].T).sum()
            if gain+1e-10>=old:
                words[k],u[k],w[k]=bw,bu,nw
                x[k].fill(0.); x[k,:len(nx)]=nx
            res-=x[k].T@x[k]
        value=float(np.linalg.norm(res))
        assert value<=trace[-1]+1e-9,(value,trace[-1])
        trace.append(value)
    np.testing.assert_allclose(exact_loss(t,pair,u,w),trace[-1],atol=2e-10)
    return words,u,w,trace

def run(base,s14,out,nplanes,sweeps):
    target,pair,e=read_target(s14);n=pair.n
    with np.load(base,allow_pickle=False) as d:
        old,w,bits=d["words"],d["w"],int(d["bits"])
    r,b,c=w.shape; unit=np.pi/(1<<(bits-1))
    ww=gauge_words(old.reshape(-1,75),e,bits)[0]
    u,_=chart(ww*unit,e,n);u=u.reshape(r,b,n)
    _,lead=first_words(u,w,e,bits)
    table=np.concatenate((lead,ww))
    orig=table.copy()
    residual=target.copy()
    x=w.transpose(0,2,1)@pair.feature(u)
    for a in x:residual-=a.T@a
    g=np.array([group_value_gradient(ww[k*b:(k+1)*b]*unit,pair,e,w[k],residual+x[k].T@x[k])[1] for k in range(r)])
    grad=np.concatenate((np.zeros((n,75)),g.reshape(-1,75)*unit))
    curvature=np.concatenate((np.full((n,75),.002),
         np.broadcast_to(np.sum(np.square(w),axis=2).reshape(-1,1)*3*unit**2,(r*b,75))))
    proposals=[(cost_rank(table,grad,curvature,i,i+J,bits),i) for i in range(75-J)]
    locks=[];used=set()
    for (risk,change,cols,step,h),i in sorted(proposals,key=lambda x:(x[0][0],x[1])):
        j=i+J
        if i in used or j in used:continue
        used.update((i,j))
        table[change,cols]=(table[change,cols]+step)%(1<<bits)
        locks.append((i,j,h))
        if len(locks)>=nplanes:break
    for i,j,h in locks:
        np.testing.assert_array_equal((table[:,i]^table[:,j])&1,h[np.arange(len(table))>>L])
    rows=[]
    for arm,arm_locks,upper in [("control",[],orig),("cofit",locks,table)]:
        words,u,w2,trace=constrained_polish(target,pair,e,bits,upper[n:].reshape(r,b,75),w,arm_locks,sweeps)
        d,first=first_words(u,w2,e,bits)
        for i,j,h in arm_locks:
            _,cols,step=choose_flip(first,np.zeros(first.shape),np.ones(first.shape),i,j,bits)
            jj=np.flatnonzero(((first[:,i]^first[:,j])&1)!=h[np.arange(n)>>L])
            first[jj,cols[jj]]=(first[jj,cols[jj]]+step[jj])%(1<<bits)
        actual=np.concatenate((first,words.reshape(-1,75)))
        assert admissible(actual,bits).all()
        for i,j,h in arm_locks:
            np.testing.assert_array_equal((actual[:,i]^actual[:,j])&1,h[np.arange(len(actual))>>L])
        m=evaluate_words(d,actual,e,bits)
        np.testing.assert_allclose(m["error_2"],trace[-1],atol=1e-10)
        cost=[build_cached_prefix(bd,bits,L,0,compress_output=True)
              for bd in batch_deltas(actual,J)]
        t=sum(int(x.operation_statistics().num_toffoli_like) for x in cost)
        width=max(x.num_qubits for x in cost)
        archive=out/f"{arm}.npz"
        np.savez_compressed(archive,u=u,w=w2,bits=bits,words=words,tree_edges=e,actual=actual)
        row=dict(arm=arm,shape=[r,b,c],bits=bits,locks=[(i,j,np.flatnonzero(h).tolist()) for i,j,h in arm_locks],
                 sweeps=sweeps,e2_ha=m["error_2"],e1_diagnostic_ha=m["error_1"],trajectory=trace,
                 passes_official_word_gates=bool(passes_accuracy(m)),angle_forward_T=t,angle_peak_qubits=width,
                 archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
        rows.append(row);print(json.dumps(row),flush=True)
        (out/"receipt.json").write_text(json.dumps(dict(scope=__doc__,
            base_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),J=J,L=L,arms=rows),indent=2)+"\n")

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("base",type=Path);a.add_argument("s14",type=Path);a.add_argument("out",type=Path)
    a.add_argument("--planes",type=int,default=24);a.add_argument("--sweeps",type=int,default=2)
    q=a.parse_args();q.out.mkdir();run(q.base,q.s14,q.out,q.planes,q.sweeps)
