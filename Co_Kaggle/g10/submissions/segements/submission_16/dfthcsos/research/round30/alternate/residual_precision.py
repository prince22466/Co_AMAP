"""Profile actual FeMoCo group residual over compiler-priced sparse coordinate precision cohorts."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from scipy.linalg import norm,qr
from dfthcsos.verify import load_inputs,evaluate_words,resource_costs
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.circuits import read_circuit_family,register_layout
from quantized_pursuit import read_target,fit_block
from asym_precision import (decode,sha,N,S14_PIN,COMPACT_PIN,J,BITS,FINAL, Pricing,bit_table,
                            int_words,wrap,build_cached_prefix,check)
from compact_lookup_frontier import mixed_count
from prefix_dfs import anf_coefficients,output_basis
from rebase_lookup import quotient_rebase
from iterated_basis import refine

def derivative(w,x,U,M,pair,words,edges):
    # x is nonpadded here (rank can be <C). Envelope gradient of the
    # actual fixed-geometry optimal group loss with respect to its orbital rows.
    Ract=(x@M)-(x@x.T)@x
    g=-8.*np.einsum('bij,bj->bi',pair.unpack(w[:,:len(x)]@Ract),U,optimize=True)
    state=np.zeros_like(U)
    state[:,0]=1.
    theta=words*2*np.pi/(1<<BITS)
    c=np.cos(theta);s=np.sin(theta)
    after=np.zeros((*words.shape,2))
    for k,(i,j) in enumerate(edges):
        a,b=state[:,i].copy(),state[:,j].copy()
        state[:,i]=after[:,k,0]=c[:,k]*a-s[:,k]*b
        state[:,j]=after[:,k,1]=s[:,k]*a+c[:,k]*b
    np.testing.assert_allclose(state,U,atol=2.e-14,rtol=0.)
    out=np.zeros_like(theta)
    for k in range(len(edges)-1,-1,-1):
        i,j=edges[k]
        a,b=g[:,i].copy(),g[:,j].copy()
        out[:,k]=-a*after[:,k,1]+b*after[:,k,0]
        g[:,i]=c[:,k]*a+s[:,k]*b
        g[:,j]=-s[:,k]*a+c[:,k]*b
    return out*2*np.pi/(1<<BITS) # gradient per integer angular lattice unit

class FixedBasis(Pricing):
    """Fixed exact CNOT transforms plus stock fallback, without a new basis search per trial."""
    def __init__(self,table,shape,passes):
        super().__init__(table,shape)
        self.fixed=[]
        self.memo={}
        self.passes=passes
        for dd in batch_deltas(table,J):
            raw=bit_table(dd,BITS)
            choices=[]
            for l,q,aux in self.config:
                _,ops,_=refine(raw,l,3,passes)
                choices.append((l,q,aux,ops))
            self.fixed.append(choices)
    def slot(self,idx,dd,ret=False):
        key=idx,dd.tobytes()
        if not ret and key in self.memo:return self.memo[key]
        raw=bit_table(dd,BITS)
        records=[]
        for l,q,aux,ops in self.fixed[idx]:
            tab=raw.copy()
            for a,b in ops:
                tab[:,b]^=tab[:,a]
            for label,t,o in [('fixed',tab,ops),('stock',*quotient_rebase(raw,l)[:2])]:
                f=anf_coefficients(output_basis(t)[0])
                exact=int(mixed_count(f,l,0)+aux)
                records.append(((exact,q,l,label),t,o))
        best=min(records,key=lambda a:a[0])
        if ret:return best
        if len(self.memo)>7000:self.memo.clear()
        self.memo[key]=best[0]
        return best[0]
    def table(self,t):
        return self.from_batches([self.slot(i,x) for i,x in enumerate(batch_deltas(t,J))])
    def replace_group(self,t,c,ii,cols,new):
        w=t.copy();w[ii]=new
        dd=batch_deltas(w,J)
        changed={k for i in cols for k in (i//J,1+i//J) if k<len(dd)}
        cc=list(c['layout'])
        for i in changed:
            cc[i]=self.slot(i,dd[i])
        return w,self.from_batches(cc)
    def emit(self,tab,recipe,dst,inp):
        dst.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(dst/'submission.npz',angle_words=tab)
        receipts=[]
        for i,delta in enumerate(batch_deltas(tab,J)):
            v,t,ops=self.slot(i,delta,ret=True)
            assert v==recipe['layout'][i]
            tm,q,l,label=v
            c=wrap(build_cached_prefix(int_words(t,BITS),BITS,l,0,compress_output=True),ops)
            assert (c.operation_statistics().num_toffoli_like,c.num_qubits)==(tm,q)
            f=dst/f'angle_k_{i}.kmb'
            c.to_file(f,format='kmb')
            receipts.append(dict(T=tm,Q=q,L=l,chosen=label,sha256=sha(f)))
        circ=read_circuit_family(dst)
        report=resource_costs(inp,circ,BITS,2*recipe['angle_T_pass'])
        assert report['toffoli']==recipe['total_T'] and report['qubits']==recipe['total_Q'] and report['angles_within_cap']
        check(dst,seed=52144)
        n=len(register_layout(circ).selection)
        return dict(angle_word_lookup='PASS',cases=len(circ)*8*(1<<n),batches=receipts,official_resource_api=report)

def offer_columns(old,grad,sweep):
    B,A=old.shape
    # A proposal spends precision on a cohort rather than changing entire
    # word rows. Good offers move few or many physically related orbitals.
    idx=np.argsort(-np.sum(np.abs(grad),axis=0),kind='stable')[:14]
    size=(4,9,B) if sweep%2==0 else (3,7,14,B)
    offers=[]
    for i in idx:
        choose=np.argsort(-abs(grad[:,i]),kind='stable')
        s=np.sign(grad[:,i]).astype(int)
        for k in size:
            for d in (1,2):
                use=choose[:k]
                new=old.copy()
                new[use,i]=(new[use,i]-d*s[use])%(1<<BITS)
                merit=float(np.abs(grad[use,i]).sum())*(1. if d==1 else 1.35)
                if merit>1.e-12:offers.append((merit,new,(int(i),),d,k))
    offers.sort(key=lambda i:-i[0])
    # Keep several distinct high-value coordinate families rather than fill
    # the whole shortlist with identical angle columns.
    fam={}
    for o in offers:
        fam.setdefault(o[2],[]).append(o)
    shortlist=[]
    for k in (0,1,2,4):
        for vec in list(fam.values())[:6]:
            if k<len(vec):
                shortlist.append(vec[k])
    for jj in range(1,min(4,len(fam))):
        x1=list(fam.values())[0][0];x2=list(fam.values())[jj][0]
        tp=x1[1].copy()
        tp[:,x2[2]]=x2[1][:,x2[2]]
        shortlist.append((x1[0]+x2[0],tp,x1[2]+x2[2],0,0))
    return shortlist

def solve(target,pair,edges,A,W,pricing,sweeps,arm,evals):
    R,B,C=W.shape
    tab=A.copy();card=pricing.table(tab)
    ww=W.copy()
    # Read exact word geometry first, not archived unquantized U.
    U=decode(tab[N:],edges,BITS).reshape(R,B,N)
    F=pair.feature(U)
    X=W.transpose(0,2,1)@F
    e=target.copy()
    for x in X:e-=x.T@x
    log=[dict(E2_Ha=float(norm(e)),pass0=True,lookup_T=card['angle_T_pass'])]
    ised=[]
    for s in range(sweeps):
        order=sorted(range(R),key=lambda i:-norm(ww[i]))
        if s%2:order=order[::-1]
        for j in order:
            jo=slice(N+j*B,N+(j+1)*B)
            old=tab[jo]
            e+=X[j].T@X[j]
            old_g,w,x=fit_block(e,F[j],C)
            best=(old_g,w,x,U[j],F[j],tab,card,dict(move=False))
            nprop=0
            if arm!='control':
                grad=derivative(w,x,U[j],e,pair,old,edges)
                ops=offer_columns(old,grad,s)
                # Crosscheck actual circuit costs before solver work. Expand
                # candidate list if today's selected exact priced groups miss.
                docs=[]
                seen=set()
                for val,tp,col,d,k in ops:
                    key=tp.tobytes()
                    if key in seen:continue
                    seen.add(key)
                    nt,nc=pricing.replace_group(tab,card,jo,col,tp)
                    if nc['proxy_lambda52']>FINAL:continue
                    add=max(0,nc['angle_T_pass']-card['angle_T_pass'])
                    priority=val/(1.+(.05*add if arm=='residual-price' else 0.))
                    docs.append((priority,tp,col,d,k,nt,nc,val))
                for _,tp,col,d,k,nt,nc,v in sorted(docs,key=lambda d:-d[0])[:evals]:
                    nu=decode(tp,edges,BITS);f=pair.feature(nu)
                    ng,nw,nx=fit_block(e,f,C)
                    nprop+=1
                    if ng>best[0]+2.e-13:
                        stat=dict(move=True,edge_ids=col,delta=d,k=k,proxy=v,
                                  cells_moved=int((tp!=old).sum()),T_delta=nc['angle_T_pass']-card['angle_T_pass'])
                        best=(ng,nw,nx,nu,f,nt,nc,stat)
            gain,ww[j],z,U[j],F[j],tab,card,trace=best
            X[j].fill(0.);X[j,:len(z)]=z
            e-=X[j].T@X[j]
            ised.append(dict(sweep=s,group=j,candidates_tested=nprop,gain_squared=gain-old_g,**trace))
        stamp=dict(sweep=s+1,E2_Ha=float(norm(e)),T=card['angle_T_pass'],
                   lambda52_cost=card['proxy_lambda52'],
                   accepted=sum(x['move'] for x in ised if x['sweep']==s))
        log.append(stamp)
        assert log[-1]['E2_Ha']<=log[-2]['E2_Ha']+5.e-13
        print(arm,stamp,flush=True)
    Q=qr(F.reshape(-1,len(e)).T,mode='economic',check_finite=False)[0]
    projected=Q.T@(target@Q)
    floor=np.sqrt(max(0.,float(np.vdot(target,target)-np.vdot(projected,projected))))
    return tab,U,ww,card,log,ised,float(floor)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('anchor',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--passes',type=int,default=3);p.add_argument('--sweeps',type=int,default=3)
    p.add_argument('--evals',type=int,default=8)
    p.add_argument('--arms',nargs='+',default=['control','residual-price'])
    p.add_argument('--emit',nargs='*',default=['residual-price'])
    a=p.parse_args()
    assert [sha(a.s14),sha(a.anchor)]==[S14_PIN,COMPACT_PIN]
    a.out.mkdir(parents=True,exist_ok=False)
    t,pair,_=read_target(a.s14);ref=load_inputs(a.s14)
    dd=np.load(a.anchor)
    edges=dd['tree_edges'];A=dd['actual'];W=dd['w']
    pr=FixedBasis(A,W.shape,a.passes)
    result=dict(s14_sha256=S14_PIN,anchor_sha256=COMPACT_PIN,shape=W.shape,sweeps=a.sweeps,
                basis_passes=a.passes,evaluate_proposals_per_group=a.evals,arms=[])
    for arm in a.arms:
        tab,u,w,card,tr,props,floor=solve(t,pair,edges,A,W,pr,a.sweeps,arm,a.evals)
        inputs=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=ref.params['H1_I'],Hsym_lower=ref.params['Hsym_lower']))
        raw=evaluate_words(inputs,tab,edges,BITS)
        metrics={k:bool(v) if isinstance(v,(bool,np.bool_)) else float(v) if np.isfinite(v) else None for k,v in raw.items()}
        assert abs(metrics['error_2']-tr[-1]['E2_Ha'])<2.e-8
        path=a.out/(arm+'.npz')
        np.savez_compressed(path,u=u,w=w,bits=np.array(BITS),actual=tab,tree_edges=edges,
                            H1_I=ref.params['H1_I'],Hsym_lower=ref.params['Hsym_lower'])
        stat=dict(arm=arm,plan=card,metrics=metrics,chart_sha256=sha(path),trace=tr,visits=props,
                  row_column_cells_changed=int(np.count_nonzero(tab!=A)),relaxed_projector_floor_Ha=floor)
        result['arms'].append(stat)
        (a.out/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(arm,'DONE',metrics['error_2'],card['angle_T_pass'],floor,flush=True)
        if arm in a.emit:
            # Fresh basis optimization is offered in addition to the held
            # compilation, not a mandatory verdict or changed chemistry.
            new=FixedBasis(tab,W.shape,a.passes)
            repriced=new.table(tab)
            if repriced['proxy_lambda52']<card['proxy_lambda52']:
                stat['frozen_exact_delta_pricing']=card
                stat['plan']=repriced
                stat['exact_lookup']=new.emit(tab,repriced,a.out/f'exact-{arm}',inputs)
            else:
                stat['exact_lookup']=pr.emit(tab,card,a.out/f'exact-{arm}',inputs)
            (a.out/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
