"""Group-aware compression and trust-checked discrete seven-bit block descent for FeMoCo."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.linalg import qr, solve_triangular, eigh
from dfthcsos.verify import load_inputs
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from row_screen import get_target,span

def pack(U,p,q,scale):
    return U[:,p]*U[:,q]*scale

def prune(P,w,b):
    # Approximate each original group's own rank-45 covariance before joint optimization.
    r,orig,d=P.shape; masks=[]; ws=[]
    for block,wie in zip(P,w):
        _,rr=qr(block.T,mode='economic',check_finite=False)
        inv=solve_triangular(rr,np.eye(orig),check_finite=False)
        H=inv@inv.T
        active=np.ones(orig,dtype=bool); W=wie.copy()
        for k in range(orig-b):
            A=W.T@block
            h=np.maximum(np.diag(H),1e-30)
            Y=W/np.sqrt(h[:,None])
            val=np.maximum(0.,2*np.sum((Y@(A@A.T))*Y,axis=1)-np.sum(Y**2,1)**2)
            drop=np.argmin(np.where(active,val,np.inf))
            v=H[:,drop]/np.sqrt(h[drop])
            W-=np.outer(v,Y[drop])
            W[drop]=0
            H-=np.outer(v,v)
            active[drop]=False
        masks.append(active);ws.append(W[active])
    return np.array(masks),np.array(ws)

def fit(P,W,target,sweeps):
    r,b,d=P.shape;c=W.shape[2];fs=[];rrs=[];mom=[]
    for i in range(r):
        q,rr=qr(P[i].T,mode='economic',check_finite=False)
        fs.append(q.T);rrs.append(rr)
        a=rr@W[i];mom.append(a@a.T)
    f=np.array(fs);mom=np.array(mom)
    xt=(f.reshape(-1,d)@f.reshape(-1,d).T).reshape(r,b,r,b).transpose(0,2,1,3)
    proj=f@target@f.transpose(0,2,1)
    for i in range(r):
        for j in range(r):
            if i!=j: proj[i]-=xt[i,j]@mom[j]@xt[j,i]
    for _ in range(sweeps):
        for i in range(r):
            ev,e=eigh(proj[i],subset_by_index=[b-c,b-1],driver='evr',check_finite=False)
            F=e*np.sqrt(np.maximum(ev,0))
            new=F@F.T
            W[i]=solve_triangular(rrs[i],F,check_finite=False)
            delta=new-mom[i];mom[i]=new
            for j in range(r):
                if i!=j: proj[j]-=xt[j,i]@delta@xt[i,j]
    return W

def measure(P,W,T):
    X=(W.transpose(0,2,1)@P).reshape(-1,P.shape[-1])
    residual=X.T@X-T
    return np.linalg.norm(residual),residual

def word_proposals(words,edges,U,feat_grad,p,q,scale):
    N=U.shape[1]; b=len(words); rr=np.arange(b)
    G=np.zeros((b,N,N)); G[:,p,q]=feat_grad*scale
    adj=((G+G.transpose(0,2,1))@U[:,:,None])[:,:,0]
    state=U.copy(); grad=np.empty(words.shape)
    for j in reversed(range(len(edges))):
        x,y=edges[j]
        sx,sy=state[:,x].copy(),state[:,y].copy()
        ax,ay=adj[:,x].copy(),adj[:,y].copy()
        grad[:,j]=-ax*sy+ay*sx
        theta=words[:,j]*np.pi/64; co=np.cos(theta); si=np.sin(theta)
        state[:,x]=co*sx+si*sy; state[:,y]=-si*sx+co*sy
        adj[:,x]=co*ax+si*ay; adj[:,y]=-si*ax+co*ay
    return grad

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--input',required=True,type=Path);a.add_argument('--out',required=True,type=Path)
    a.add_argument('--B',type=int,default=111);a.add_argument('--cycles',type=int,default=12)
    a.add_argument('--freeze-words',action='store_true',help='matched control: do not propose word changes')
    a.add_argument('--start-sweeps',type=int,default=10);a.add_argument('--fit-sweeps',type=int,default=2)
    a=a.parse_args(); m=load_inputs(a.input);T,p,q,scale=get_target(m)
    with np.load(a.input,allow_pickle=False) as g:
        w=g['W']; edges=g['tree_edges']; words=g['angle_words'][76:].astype(int)
    R,B,C=w.shape
    if not C<=a.B<=B: raise ValueError('bad B')
    P=pack(reconstruct_u_vectors(words/64.,edges),p,q,scale).reshape(R,B,-1)
    keep,W=prune(P,w,a.B); words=words[keep.ravel()]; D=P.shape[-1];P=P[keep].reshape(R,a.B,D)
    U=reconstruct_u_vectors(words/64.,edges)
    info={'shape':[R,a.B,C],'method':'rank-45 PSD groupwise drop, tune actual seven-bit words','pre_refit_E2_ha':float(measure(P,W,T)[0]),'initial_unrestricted_error_floor_ha':span(P.reshape(-1,D),T)[-1]}
    W=fit(P,W,T,a.start_sweeps)
    E,res=measure(P,W,T); e0=E
    info['initial_grouped_psd_E2_ha']=float(E)
    if a.freeze_words:
        W=fit(P,W,T,a.cycles*a.fit_sweeps)
        info['freeze_words']=True
        info['total_sweeps']=a.start_sweeps+a.cycles*a.fit_sweeps
        info['final_grouped_psd_E2_ha']=float(measure(P,W,T)[0])
        a.out.write_text(json.dumps(info,indent=2)+'\n')
        return
    report=[];info['trace']=report
    for cycle in range(a.cycles):
        X=W.transpose(0,2,1)@P; G=(W@X).reshape(-1,D)
        grad=word_proposals(words,edges,U,4*(G@res),p,q,scale)
        # Try the two most promising distinct angles per row, scoring every legal single move
        # exactly before attempting simultaneous non-overlapping discrete updates.
        pos=np.argsort(np.abs(grad),axis=1)[:,-2:]
        best=np.zeros(len(words)); best_j=np.zeros(len(words),int); best_v=best_j.copy()
        for rank in [0,1]:
            j=pos[:,rank]; ww=words.copy(); idx=np.arange(len(words))
            values=(ww[idx,j]-np.sign(grad[idx,j]).astype(int))%128;ww[idx,j]=values
            u2=reconstruct_u_vectors(ww/64.,edges); F2=pack(u2,p,q,scale)
            d=F2-P.reshape(-1,D)
            s=np.sum(W**2,axis=2).ravel()
            Ad=d@res; gd=np.einsum('ij,ij->i',G,d);dd=np.einsum('ij,ij->i',d,d);gg=np.einsum('ij,ij->i',G,G)
            delta=4*np.einsum('ij,ij->i',G,Ad)+2*s*np.einsum('ij,ij->i',d,Ad)+2*gg*dd+2*gd**2+4*s*gd*dd+s*s*dd*dd
            better=delta<best;best[better]=delta[better];best_j[better]=j[better];best_v[better]=values[better]
        order=np.argsort(best);valid=int(np.sum(best<-1e-13))
        base=float(E);chosen=0;epick=E; nextP=P; nextU=U; next_words=words
        # Evaluate full loss, including interactions between simultaneous changes
        for size in sorted({min(x,valid) for x in (1,4,16,64,256,len(words))}):
            if size==0: continue
            ids=order[:size];ww=words.copy();ww[ids,best_j[ids]]=best_v[ids]
            uu=U.copy();uu[ids]=reconstruct_u_vectors(ww[ids]/64.,edges)
            pp=P.reshape(-1,D).copy();pp[ids]=pack(uu[ids],p,q,scale); pp=pp.reshape(P.shape)
            err=measure(pp,W,T)[0]
            if size==1 and abs(err**2-E**2-best[ids[0]])>1e-9:raise ValueError('incremental objective mismatch')
            if err<epick:epick=err;nextP=pp;nextU=uu;next_words=ww;chosen=size
        P,U,words=nextP,nextU,next_words
        W=fit(P,W,T,a.fit_sweeps)
        E,res=measure(P,W,T)
        if E>base+1e-8: raise ValueError(f'not monotone {base} {E}')
        report.append({'cycle':cycle+1,'beneficial_single_moves':valid,'accepted_words':chosen,'E2_pre_weight_refit_ha':float(epick),'E2_after_refit_ha':float(E)})
        print(report[-1],flush=True);a.out.write_text(json.dumps(info,indent=2)+'\n')
        if chosen==0 and E>base-1e-8: break
    info['final_unrestricted_error_floor_ha']=span(P.reshape(-1,D),T)[-1];info['final_grouped_psd_E2_ha']=float(E)
    a.out.write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':main()
