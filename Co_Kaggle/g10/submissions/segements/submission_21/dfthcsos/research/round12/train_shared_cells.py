"""Loss-aware discrete optimization of shared FeMoCo codebook entries at fixed PSD weights.

Keep the first raw batch and all upper angle bits exact; elsewhere use the
same fitted rank-one XOR codebook for the low four bits as the budgeted
selective-planes run. Rank shared-table flips by angular derivative and their
exact word displacement. Accept a trial block only on a strict decrease in
the true full packed E2, not on the surrogate score.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from codebook import compute_target, screen


def angular_pullback(words, du, edges):
    n=len(edges)+1
    v=np.zeros((len(words),n))
    v[:,0]=1.
    amp=np.empty(words.shape)
    theta=(np.pi/64)*words
    cs=np.cos(theta);sn=np.sin(theta)
    for j,(p,c) in enumerate(edges):
        amp[:,j]=v[:,p]
        v[:,c]=amp[:,j]*sn[:,j]
        v[:,p]=amp[:,j]*cs[:,j]
    g=du.copy();res=np.empty_like(amp)
    for j in reversed(range(len(edges))):
        p,c=edges[j]
        res[:,j]=(np.pi/64)*amp[:,j]*(cs[:,j]*g[:,c]-sn[:,j]*g[:,p])
        g[:,p]=cs[:,j]*g[:,p]+sn[:,j]*g[:,c]
    return v,res


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--verifier',type=Path,required=True)
    a.add_argument('--candidate',type=Path,required=True)
    a.add_argument('--fit-words',type=Path,required=True)
    a.add_argument('--output',type=Path,required=True)
    a.add_argument('--local-words',type=Path)
    a.add_argument('--steps',type=int,default=12)
    a.add_argument('--local-circuits',type=Path,help='write fitted lookup circuits for independent checking')
    a.add_argument('--r04-first-lane',type=Path,help='original, independently verified Round04 lane 0; needed when emitting')
    opt=a.parse_args()
    res=opt.candidate/'research'
    sys.path[:0]=[str(opt.verifier.resolve().parent),str((res/'round01').resolve()),str((res/'round07').resolve())]
    from dfthcsos.verify import load_inputs
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
    from grouped_train import Model, orthonormalize_groups, pack_orbitals,project_initial
    from compile_xor import build
    with np.load(opt.candidate/'submission.npz',allow_pickle=False) as dat:
        T=dat['angle_words'].astype('uint8'); edges=dat['tree_edges']
    with np.load(opt.fit_words,allow_pickle=False) as dat:
        low=dat['angle_words'].astype('uint8')&15
    h=np.arange(len(T))>>4;l=np.arange(len(T))&15
    L=low[:16].copy(); H=low[::16]^L[0]
    assert np.array_equal(H[h]^L[l],low)
    def table(H,L):
        w=(T&240)|(H[h]^L[l]); w[:,:5]=T[:,:5];return w
    m=load_inputs(opt.candidate/'submission.npz')
    target,p,q,scale=compute_target(m)
    r,b,c=m.w.shape
    w0=table(H,L)
    n=76
    def rows(w):return reconstruct_u_vectors(w[n:]/64.,edges)
    u=rows(w0).reshape(r,b,n)
    K,V=orthonormalize_groups(pack_orbitals(u,p,q,scale))
    coef,signs,ini=project_initial(target,V,c,10,False)
    assert np.all(signs==1)
    model=Model(target,K,signs,n,p,q,scale)
    def flat(w):return np.r_[rows(w).ravel(),coef.ravel()]
    loss=model.achieved(flat(w0));start=float(loss)
    costs=[]
    trace=[]
    for step in range(opt.steps):
        words=table(H,L);vec=flat(words)
        fast,grad=model.objective(vec)
        assert abs(fast-loss**2)<1e-7
        check,g=angular_pullback(words[n:],grad[:model.u_size].reshape(-1,n),edges)
        assert np.max(abs(check-vec[:model.u_size].reshape(-1,n)))<1e-12
        fullg=np.zeros(T.shape);fullg[n:]=g;fullg[:,:5]=0
        # Exact ± 1, 2, 4 or 8 word displacement whenever one shared cell bit flips.
        all_scores=[]
        for bit in (1,2,4,8):
            d=(1.-2.*((words&bit)!=0))*bit*fullg
            high=np.zeros_like(H,dtype=float);np.add.at(high,h,d)
            low=np.zeros_like(L,dtype=float);np.add.at(low,l,d)
            all_scores.append(np.r_[high.ravel(),low.ravel()])
        gs=np.stack(all_scores)
        order=np.argsort(gs,axis=None,kind='stable')
        accept=False
        for num in (32,8,2,1):
            proposal_H=H.copy();proposal_L=L.copy();seen=set()
            for ind in order:
                bi,idx=divmod(int(ind),gs.shape[1])
                if gs[bi,idx]>=0:break
                if idx in seen:continue
                ar,ix=(proposal_H,idx) if idx<H.size else (proposal_L,idx-H.size)
                ar.flat[ix]^=1<<bi
                seen.add(idx)
                if len(seen)==num:break
            candidate=table(proposal_H,proposal_L);new=float(model.achieved(flat(candidate)))
            if new<loss-1e-10:
                H,L,loss=proposal_H,proposal_L,new;accept=True;break
        trials=4 if not accept else (32,8,2,1).index(num)+1
        if not accept:
            # Large-bit displacements can be misleading under linearization.
            # Try several different 1-bit candidates using smaller trust regions.
            for bi in (0,1,2):
                for idx in np.argsort(gs[bi],kind='stable')[:6]:
                    if gs[bi,idx]>=0:continue
                    proposal_H=H.copy();proposal_L=L.copy()
                    ar,ix=(proposal_H,idx) if idx<H.size else (proposal_L,idx-H.size)
                    ar.flat[ix]^=1<<bi
                    candidate=table(proposal_H,proposal_L);new=float(model.achieved(flat(candidate)))
                    trials+=1
                    if new<loss-1e-10:
                        H,L,loss=proposal_H,proposal_L,new;accept=True;num=1;break
                if accept:break
        row=dict(step=step+1,proposed_bits=num,trial_blocks=trials,accepted=accept,actual_grouped_E2_ha=loss)
        trace.append(row)
        print(row,flush=True)
        if not accept: break
    words=table(H,L);delta=batch_deltas(words,5)
    # First delta is literally unchanged; use the verified R04 lane there.
    anchor=json.loads((res/'round04/receipts/high-cache-circuits.json').read_text())
    counts=[anchor[0]['toffoli_like']];widths=[anchor[0]['qubits']]
    dest=opt.local_circuits
    if dest is not None:
        import shutil
        if opt.r04_first_lane is None or not opt.r04_first_lane.is_file():raise ValueError("need R04 lane 0")
        if dest.exists() and any(dest.iterdir()):raise ValueError("nonempty circuit dir")
        dest.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(opt.r04_first_lane,dest/'angle_k_0.kmb')
        np.savez(dest/'submission.npz',angle_words=words,tree_edges=edges)
    for k,d in enumerate(delta[1:],1):
        circ=build(d,7,4);counts.append(int(circ.operation_statistics().num_toffoli_like))
        widths.append(circ.num_qubits)
        if dest is not None:circ.to_file(dest/f'angle_k_{k}.kmb',format='kmb')
    if max(widths)>128:raise ValueError("width overflow")
    audit=screen(words,m,edges,target,p,q,scale)
    out=dict(steps_requested=opt.steps,init_weight_sweeps=10,
      scope='accepted only true grouped PSD E2 decreases; weights fixed after 10 initialization sweeps; full objective, not verifier score',
      start_grouped_E2_ha=start,final_grouped_E2_ha=loss,
      unchanged_initial_grouped_control_ha=start,code_cells_update_history=trace,
      final_lookup_toffoli_per_pass=sum(counts),counts=counts,widths=widths,
      final_unrestricted_covariance_floor_ha=audit['unrestricted_fixed_orbitals_E2_floor_ha'],
      final_encoded_sha256=hashlib.sha256(words.tobytes()).hexdigest())
    opt.output.write_text(json.dumps(out,indent=2)+'\n')
    if opt.local_words is not None:np.savez(opt.local_words,angle_words=words,tree_edges=edges)
    print({k:v for k,v in out.items() if k not in ('code_cells_update_history','widths','counts')},flush=True)


if __name__=='__main__':main()
