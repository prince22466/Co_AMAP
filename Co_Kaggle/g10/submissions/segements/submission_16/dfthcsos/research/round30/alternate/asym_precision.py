"""Fixed FeMoCo: molecular sensitivity weighted nonuniform angles under exact ANGLE pricing."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.linalg import norm, qr
from scipy.optimize import linear_sum_assignment
from quantized_pursuit import read_target,fit_block
from dfthcsos.verify import load_inputs,evaluate_words
from compact_qrom import bit_table
from compact_lookup_frontier import dfs_dims,mixed_count,score_card
from prefix_dfs import anf_coefficients,output_basis
from rebase_lookup import quotient_rebase,int_words,wrap
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.circuits import read_circuit_family,register_layout
from dfthcsos.verify import resource_costs
from prefix_dfs import build_cached_prefix
from check_words import check

S14_PIN='14d5cc25eb3bf82a9ccb87c811db28d127bef6d28697dd190dc1e875de3bfe69'
DENSE_PIN='875a911c96df0e393e95bae8abe4a44d24d409ae6be8b8e4bbda3248781a3cfe'
COMPACT_PIN='d38bf9ed0a7c394d507301bcab1be57574b8da6895b356937a7b77dfc54c1d0c'
FINAL=3355599588.3155375/30
N=76;J=8;BITS=5

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def at_precision(a,q,src=6,out=5):
    cs=1<<(src-q)
    return (np.rint(a/cs).astype(np.int64)% (1<<q))*(1<<(out-q))

def decode(tab,edges,bits,live=False):
    v=np.zeros((len(tab),len(edges)+1))
    v[:,0]=1.
    amp=np.zeros_like(tab,dtype=float)
    for k,(i,j) in enumerate(edges):
        a,b=v[:,i].copy(),v[:,j].copy()
        t=tab[:,k]*2*np.pi/(1<<bits)
        c,s=np.cos(t),np.sin(t)
        v[:,i]=c*a-s*b
        v[:,j]=s*a+c*b
        amp[:,k]=a*a+b*b
    return (v,amp) if live else v

class Pricing:
    """Same J, address ordering and compiler implementation in all arms."""
    def __init__(self,table,shape):
        self.n=(len(table)-1).bit_length()
        self.shape=shape
        self.config=[(l,*dfs_dims(self.n,J*BITS,l,0)) for l in (5,6)]
        self.pricecache={}
    def one(self,t):
        key=t.tobytes()
        if key in self.pricecache:return self.pricecache[key]
        bs=bit_table(t,BITS)
        rows=[]
        for l,q,aux in self.config:
            tb=quotient_rebase(bs,l)[0]
            cnt=int(mixed_count(anf_coefficients(output_basis(tb)[0]),l,0)+aux)
            rows.append((cnt,q,l))
        ans=min(rows)
        if len(self.pricecache)>15000:self.pricecache.clear()
        self.pricecache[key]=ans
        return ans
    def from_batches(self,parts):
        t=sum(x[0] for x in parts);q=max(x[1] for x in parts)
        return score_card(self.shape,BITS,J,t,q,'mixed quotient DFS (K=0)',layout=parts)
    def table(self,t):
        pp=[self.one(x) for x in batch_deltas(t,J)]
        return self.from_batches(pp)
    def replace(self,cur,card,edge,new_col):
        # Only the two neighboring delta tables can depend on one angle column.
        i,j=divmod(edge,J)
        w=cur.copy()
        w[N:,edge]=new_col
        dx=batch_deltas(w,J)
        c=list(card['layout'])
        for k in range(i,min(i+2,len(c))):
            c[k]=self.one(dx[k])
        return (w,self.from_batches(c))

def loss_proxy(want,offer,weight):
    error=(want.astype(float)-2.*offer)*2.*np.pi/64.
    return float(np.sum(weight*(2.-2.*np.cos(error))))

def layouts(dense,compact,edges,ww,aligned):
    u,amp=decode(dense,edges,6,live=True)
    # This is fixed-weight sensitivity, not a Frobenius E2 witness.
    s=np.linalg.norm(ww,axis=-1).ravel()
    weight=amp*(np.maximum(s,0.015*s.max())**2)[:,None]
    offer=np.stack([at_precision(dense,d) for d in range(1,6)])
    if not aligned:return offer,weight
    v=decode(compact,edges,5)
    R,B,C=ww.shape
    p=np.arange(R*B,dtype=int).reshape(R,B)
    for i,inds in enumerate(p):
        cc,dd=linear_sum_assignment(-np.square(v[inds]@u[inds].T))
        p[i,cc]=inds[dd]
    p=p.ravel()
    return dense[p],offer[:,p],weight[p],float(np.square(np.sum(v*u[p],axis=-1)).mean())

def choose(offer,want,weight,top,base,pricing,mode='ratio',limit=145):
    # Each edge can stay as is or use a denser fixed precision across all
    # molecular rows. Cold and compact baselines are separate matched arms.
    table=base.copy();card=pricing.table(table)
    levels=np.zeros(want.shape[1],dtype=int)
    rec=[];end='max move count'
    current=np.array([loss_proxy(want[:,i],table[N:,i],weight[:,i]) for i in range(len(levels))])
    errs=np.array([[loss_proxy(want[:,i],o[:,i],weight[:,i]) for i in range(len(levels))] for o in offer])
    for step in range(limit):
        moves=[]
        for i in range(len(levels)):
            for q in range(levels[i],len(offer)):
                gain=current[i]-errs[q,i]
                if gain>1.e-10:
                    moves.append((gain,i,q))
        moves.sort(reverse=True)
        picked=None
        # Same candidate queue, work quota and ceiling for control and treatment.
        for gain,i,q in moves[:top]:
            a,c=pricing.replace(table,card,i,offer[q,:,i])
            if c['proxy_lambda52']>FINAL:continue
            add=c['proxy_lambda52']-card['proxy_lambda52']
            key=gain/(max(add,0)/1.e6+.045) if mode=='ratio' else gain
            if picked is None or key>picked[0]:picked=key,gain,i,q,a,c
        if picked is None:
            # One longer candidate scan, then stop; no chemistry-driven retry.
            for gain,i,q in moves[top:]:
                a,c=pricing.replace(table,card,i,offer[q,:,i])
                if c['proxy_lambda52']<=FINAL:
                    picked=gain,gain,i,q,a,c
                    break
        if picked is None:
            end='no feasible improving coordinate precision';break
        _,gain,i,q,table,card=picked
        levels[i]=q+1;current[i]=errs[q,i]
        rec.append(dict(edge=i,q=q+1,gain_proxy=gain,T=card['angle_T_pass'],
                        changed_from_base=int(np.count_nonzero(table[N:,i]!=base[N:,i])),
                        lambda52_cost=card['proxy_lambda52']))
        if step%6==0:print(mode,'step',step,'cost',card['proxy_lambda52'],'last',i,q,'loss',current.sum(),flush=True)
    return table,card,dict(changes=rec,chosen_level_histogram=np.bincount(levels,minlength=1+len(offer)).tolist(),
                           proxy_residual=float(current.sum()),termination=end)

def fit(target,pair,table,edges,weights,sweeps):
    R,B,C=weights.shape
    u=decode(table[N:],edges,BITS).reshape(R,B,-1)
    f=pair.feature(u)
    e=target.copy()
    wc=np.zeros_like(weights)
    x=np.zeros((R,C,len(e)))
    trace=[]
    visits=sorted(range(R),key=lambda j:-norm(weights[j]))
    for k in range(sweeps):
        for i in visits if k%2==0 else visits[::-1]:
            e+=x[i].T@x[i]
            _,wc[i],xx=fit_block(e,f[i],C)
            x[i].fill(0.);x[i,:len(xx)]=xx
            e-=x[i].T@x[i]
        trace.append(float(norm(e)))
        if k:assert trace[-1]<=trace[-2]+5.e-13
    # Full thin QR includes null-space completion: *relax* rather than
    # requiring an aggressive or possibly overly pessimistic numerical cutoff.
    Q=qr(f.reshape(-1,len(e)).T,mode='economic',check_finite=False)[0]
    projected=Q.T@(target@Q)
    floor=np.sqrt(max(0.,float(np.vdot(target,target)-np.vdot(projected,projected))))
    return u,wc,trace,float(floor)

def emit(d,recipe,dst):
    dst.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(dst/'submission.npz',angle_words=d['actual'])
    parts=[]
    for i,(delta,(t,q,l)) in enumerate(zip(batch_deltas(d['actual'],J),recipe['layout'],strict=True)):
        raw=bit_table(delta,BITS)
        tr,ops,_=quotient_rebase(raw,l)
        c=wrap(build_cached_prefix(int_words(tr,BITS),BITS,l,0,compress_output=True),ops)
        assert (c.operation_statistics().num_toffoli_like,c.num_qubits)==(t,q)
        file=dst/f'angle_k_{i}.kmb'
        c.to_file(file,format='kmb')
        parts.append(dict(T=t,Q=q,L=l,sha256=sha(file)))
    circ=read_circuit_family(dst)
    inputs=load_inputs(dict(U=d['u'],W=d['w'],H2_I=d['w'].sum(axis=1),H1_I=d['H1_I'],Hsym_lower=d['Hsym_lower']))
    stat=resource_costs(inputs,circ,BITS,2*recipe['angle_T_pass'])
    assert stat['toffoli']==recipe['total_T'] and stat['qubits']==recipe['total_Q'] and stat['angles_within_cap']
    check(dst,seed=52144)
    n=len(register_layout(circ).selection)
    return dict(angle_word_lookup='PASS',cases=len(circ)*8*(1<<n),batches=parts,official_resource_api=stat)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('dense',type=Path)
    p.add_argument('anchor',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--sweeps',type=int,default=5)
    p.add_argument('--limit',type=int,default=110)
    p.add_argument('--arms',nargs='+',default=['q2','q5','adaptive','gain','compact','transport'])
    p.add_argument('--emit',nargs='*',default=['adaptive','transport'])
    a=p.parse_args()
    assert [sha(a.s14),sha(a.dense),sha(a.anchor)]==[S14_PIN,DENSE_PIN,COMPACT_PIN]
    a.out.mkdir(parents=True,exist_ok=False)
    target,pair,_=read_target(a.s14);ref=load_inputs(a.s14)
    dd=np.load(a.dense);bb=np.load(a.anchor)
    edges=dd['tree_edges'];assert np.array_equal(edges,bb['tree_edges'])
    dense=dd['actual'][N:];base=bb['actual'];w=dd['w'];shape=w.shape
    pricing=Pricing(base,shape)
    offer,weight=layouts(dense,base[N:],edges,w,False)
    aligned,aoffer,aweight,ov=layouts(dense,base[N:],edges,w,True)
    rec=dict(s14_sha256=S14_PIN,teacher_sha256=DENSE_PIN,anchor_sha256=COMPACT_PIN,
             shape=shape,bits=BITS,J=J,lambda52_ceiling=FINAL,
             aligned_projector_overlap=ov,sweeps=a.sweeps,results=[])
    for arm in a.arms:
        tab=base.copy();tr={}
        if arm in ('q2','q3','q4','q5'):
            tab[N:]=offer[int(arm[-1])-1]
        elif arm in ('adaptive','gain'):
            tab[N:]=offer[0]
            tab,_,tr=choose(offer,dense,weight,16,tab,pricing,
                            mode='ratio' if arm=='adaptive' else 'gain',limit=a.limit)
        elif arm=='transport':
            tab,_,tr=choose(aoffer,aligned,aweight,16,tab,pricing,mode='ratio',limit=a.limit)
        elif arm!='compact':raise ValueError(arm)
        card=pricing.table(tab);u,wc,errors,floor=fit(target,pair,tab,edges,w,a.sweeps)
        f=dict(U=u,W=wc,H2_I=wc.sum(axis=1),H1_I=ref.params['H1_I'],Hsym_lower=ref.params['Hsym_lower'])
        raw=evaluate_words(load_inputs(f),tab,edges,BITS)
        metrics={k:bool(v) if isinstance(v,(bool,np.bool_)) else float(v) if np.isfinite(v) else None for k,v in raw.items()}
        assert abs(metrics['error_2']-errors[-1])<2.e-8
        path=a.out/(arm+'.npz')
        archive=dict(u=u,w=wc,tree_edges=edges,bits=np.array(BITS),actual=tab,
                     H1_I=f['H1_I'],Hsym_lower=f['Hsym_lower'])
        np.savez_compressed(path,**archive)
        item=dict(arm=arm,plan=card,metrics=metrics,chart_sha256=sha(path),trace=tr,chemistry_trace=errors,
                  relaxed_union_floor_Ha=floor,word_changes_vs_compact=int((tab!=base).sum()),
                  active_precision_by_symbol_count=int((tab[N:]%2).sum()))
        rec['results'].append(item)
        (a.out/'receipt.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
        print(arm,'DONE',errors[-1],floor,card['angle_T_pass'],card['proxy_lambda52'],flush=True)
        if arm in a.emit:
            item['exact_lookup']=emit(archive,card,a.out/f'exact-{arm}')
            (a.out/'receipt.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
