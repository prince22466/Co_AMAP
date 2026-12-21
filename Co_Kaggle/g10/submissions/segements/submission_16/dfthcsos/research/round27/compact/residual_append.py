"""Grow FeMoCo b5 by coherent residual groups with exact in-loop circuit prices."""
from __future__ import annotations
import argparse, json, hashlib, math
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,norm
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target, quantize, fit_block
from compact_qrom import bit_table
from compact_lookup_frontier import dfs_dims,mixed_count,score_card
from prefix_dfs import anf_coefficients,output_basis
from rebase_lookup import quotient_rebase
from iterated_basis import refine
from teacher_union import global_projection_floor,word_e2

SHA='d38bf9ed0a7c394d507301bcab1be57574b8da6895b356937a7b77dfc54c1d0c'
CAP=111853319.61051792
J=8
BITS=5

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def compile_price(delta,l,ops):
    tb=bit_table(delta,BITS)
    q,f=dfs_dims((len(delta)-1).bit_length(),J*BITS,l,0)
    for i,j in ops:tb[:,j]^=tb[:,i]
    b,_,_=quotient_rebase(tb,l)
    return int(f+mixed_count(anf_coefficients(output_basis(b)[0]),l,0)),q

class Price:
    def __init__(self,table,shape):
        self.shape=shape
        self.j=J
        self.seedops=[]
        base=batch_deltas(table,J)
        for d in base:
            row=[]
            for l in (5,6):
                _,ops,_=refine(bit_table(d,BITS),l,3,4)
                row.append(ops)
            self.seedops.append(row)
        self.cache={}
        self.calls=0
    def __call__(self,table):
        candidates=[[],[]]
        for k,d in enumerate(batch_deltas(table,J)):
            p=d.tobytes();key=(k,p)
            if key not in self.cache:
                rr=[min(compile_price(d,l,oo),compile_price(d,l,[])) for l,oo in zip((5,6),self.seedops[k])]
                self.cache[key]=rr;self.calls+=1
                if len(self.cache)>4000:self.cache={key:rr}
            v=self.cache[key]
            candidates[0].append(v[0]);candidates[1].append(min(v))
        px=[]
        for cc in candidates:
            tx=sum(o[0] for o in cc);q=max(o[1] for o in cc)
            px.append(score_card(self.shape,BITS,J,tx,q,"exact cached anchored basis census"))
        return min(px,key=lambda z:z["proxy_lambda52"])

def pool(pair,chart,e,count_modes,limit):
    """Residual eigenmatrices, variable orbital support, and precise pair atoms."""
    n=pair.n
    val,vec=eigh((e+e.T)*.5,subset_by_index=(len(e)-count_modes,len(e)-1),check_finite=False)
    seen=set();allrows=[];names=[]
    for j in np.argsort(-val):
        if val[j]<=0.:continue
        ee,U=eigh(pair.unpack(vec[:,j]),check_finite=False)
        for k in np.argsort(-np.abs(ee),kind='stable')[:5]:
            x=U[:,k]
            for z in (2,3,4,6,8,12,20,76):
                ids=np.argsort(-np.abs(x),kind='stable')[:z]
                row=np.zeros(n);row[ids]=x[ids];row/=norm(row)
                if row[ids[0]]<0.:row=-row
                allrows.append(row);names.append(f"eigenray:{z}")
    eye=np.eye(n)
    upper=np.triu_indices(n,1)
    # Pair polarizations directly expose positive residual around a physical bond.
    for sign in (+1,-1):
        pp=(eye[upper[0]]+sign*eye[upper[1]])/np.sqrt(2.)
        ff=pair.feature(pp)
        merit=np.sum((ff@e)*ff,axis=1)
        ix=np.argsort(-merit,kind='stable')[:limit]
        allrows.extend(pp[ix]);names.extend([f"pair:{sign}"]*len(ix))
    allrows.extend(eye);names.extend(["single"]*len(eye))
    words,u=quantize(np.asarray(allrows),chart,BITS)
    packed=pair.feature(u)
    ids=np.unique(np.round(packed,12),axis=0,return_index=True)[1]
    ids.sort()
    return words[ids],u[ids],packed[ids],np.asarray(names)[ids]

def spanmat(F):
    _,s,V=np.linalg.svd(F,full_matrices=False)
    return V[s>2.e-10*s[0]]

def recv(e,F,C):
    val,wt,x=fit_block(e,F,C)
    full=np.zeros((C,e.shape[0]));full[:len(x)]=x
    return val,wt,full

def train(t,pair,u,w,sweeps):
    F=pair.feature(u);r,b,c=w.shape
    x=w.transpose(0,2,1)@F
    z=x.reshape(-1,len(t)); e=t-z.T@z
    tr=[float(norm(e))]
    for k in range(sweeps):
        for i in range(r) if k%2==0 else reversed(range(r)):
            e+=x[i].T@x[i]
            _,w[i],x[i]=recv(e,F[i],c)
            e-=x[i].T@x[i]
        tr.append(float(norm(e)))
        assert tr[-1]<=tr[-2]+2.e-8
    return w,e,tr

def prior(d,count,edges):
    u0,w0=d['u'],d['w'];R,B,C=w0.shape
    words=d['actual'];n=u0.shape[-1]
    arr=np.pad(words,((0,count*B),(0,0)))
    u=np.zeros((R+count,B,n));u[:R]=u0;u[R:,:,0]=1.
    w=np.zeros((R+count,B,C));w[:R]=w0
    return u,w,arr

def grow(t,pair,edges,d,count,targetm,sweeps,modes,slot_trials):
    R,B,C=d['w'].shape;n=pair.n
    u,w,arr=prior(d,count,edges)
    price=Price(arr,w.shape)
    base=price(arr)
    print("base",count,base,flush=True)
    records=[]
    if base["proxy_lambda52"]>CAP:
        return None,dict(initial_price=base,failed="baseline card already too expensive")
    # Explicit count-matched and work-matched zero-word group fitting controls.
    _,_,old_control=train(t,pair,d['u'],d['w'].copy(),sweeps)
    wc,e0,ctrl=train(t,pair,u.copy(),w.copy(),sweeps)
    one=word_e2(wc,u,arr,edges,BITS)
    assert abs(one-ctrl[-1])<2.e-8
    # Keep old group coefficients fixed only while proposing new groups;
    # every arm receives the same exact coupled final refit.
    X=w.transpose(0,2,1)@pair.feature(u)
    rr=X.reshape(-1,len(t)); e=t-rr.T@rr
    held=float(norm(e))
    for j in range(R,R+count):
        ws,uv,F,tags=pool(pair,edges,e,modes,110)
        Fs=F@e
        bestv=0.; active=[]
        used_slots=[]; selected=[]
        for it in range(targetm):
            Q=spanmat(pair.feature(u[j]))
            a=F@Q.T
            h=Q@e@Q.T
            ff=F-a@Q
            nrm=np.sum(ff*ff,axis=1)
            cp=Fs@Q.T-a@h
            f0=np.sum(Fs*F,axis=1)-2*np.sum(a*(Fs@Q.T),axis=1)+np.sum((a@h)*a,axis=1)
            proxy=(2.*np.sum(cp*cp,axis=1)/np.maximum(nrm,1.e-14)
                     +np.square(np.maximum(f0/np.maximum(nrm,1.e-14),0.)))
            proxy[nrm<1.e-10]=-np.inf
            if selected:proxy[selected]=-np.inf
            order=np.argsort(-proxy,kind='stable')
            free=np.array([k for k in range(B) if k not in used_slots])
            if not len(free):break
            slots=free[np.unique(np.linspace(0,len(free)-1,min(slot_trials,len(free)),dtype=int))]
            opts=[]
            for k in order[:20]:
                if not np.isfinite(proxy[k]):continue
                try_u=u[j].copy();try_u[slots[0]]=uv[k]
                g0,q0,x0=recv(e,pair.feature(try_u),C)
                if g0>bestv+1.e-10:opts.append((g0,int(k)))
            chosen=None
            for v0,k in sorted(opts,key=lambda z:-z[0]):
                result=None
                for s in slots:
                    arr[n+j*B+s]=ws[k]
                    p0=price(arr)
                    arr[n+j*B+s]=0
                    if p0["proxy_lambda52"]<=CAP and (result is None or p0["proxy_lambda52"]<result[0]["proxy_lambda52"]):
                        result=(p0,int(s))
                if result is not None:
                    chosen=(v0,k,*result);break
            if chosen is None:
                print("no feasible further move",j,it,len(opts),flush=True);break
            v0,k,p0,s=chosen
            arr[n+j*B+s]=ws[k];u[j,s]=uv[k];used_slots.append(s);selected.append(k)
            val,w[j],X[j]=recv(e,pair.feature(u[j]),C)
            assert abs(val-v0)<2.e-8
            item=dict(group=j,slot=s,arm=str(tags[k]),marginal_squared_Ha=val-bestv,
                      T_per_pass=p0["angle_T_pass"],peak_q=p0["angle_width"],cost_proxy=p0["proxy_lambda52"])
            active.append(item);bestv=val
            print("accept",item,flush=True)
        e-=X[j].T@X[j]
        records.append(dict(group=j,rows=active,alpha_fit_E2_Ha=float(norm(e)),pool=len(F)))
    # Fit the candidate with the same number of saturated group sweeps.
    w,e,trace=train(t,pair,u,w,sweeps)
    got=word_e2(w,u,arr,edges,BITS)
    assert abs(got-trace[-1])<2.e-8
    de=reconstruct_u_vectors(arr[n:]/16,edges).reshape(u.shape)
    np.testing.assert_allclose(de,u,rtol=0.,atol=5.e-13)
    np.testing.assert_array_equal(arr[:len(d['actual'])],d['actual'])
    start_floor=global_projection_floor(t,pair.feature(d['u']))
    new_floor=global_projection_floor(t,pair.feature(u))
    cooked=dict(u=u,w=w,bits=np.array(BITS),tree_edges=edges,actual=arr,words=arr[n:].reshape(R+count,B,-1))
    result=dict(baseline_hold_E2_Ha=held,seed_control_trace=old_control,shape_control_trace=ctrl,
                matched_refit_sweeps=sweeps,groups=records,E2_Ha=got,trace=trace,initial_price=base,
                price=price(arr),old_union_floor_Ha=start_floor,new_union_floor_Ha=new_floor,priced_batches=price.calls)
    return cooked,result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('seed',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--groups',nargs='+',type=int,default=[1,2])
    p.add_argument('--active',type=int,default=16);p.add_argument('--steps',type=int,default=4)
    p.add_argument('--modes',type=int,default=20);p.add_argument('--slots',type=int,default=4)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert sha(a.seed)==SHA
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));edges=d['tree_edges'];assert int(d['bits'])==BITS
    allr=dict(seed_sha256=SHA,s14_sha256=sha(a.s14),scope=__doc__,shape_base=list(d['w'].shape),arms={})
    for k in a.groups:
        data,info=grow(t,pair,edges,d,k,a.active,a.steps,a.modes,a.slots)
        if data is not None:
            dest=a.out/f'R{len(data["u"])}.npz'
            np.savez_compressed(dest,**data)
            info['archive_sha256']=sha(dest)
        allr['arms'][str(k)]=info
        (a.out/'receipt.json').write_text(json.dumps(allr,indent=2)+'\n')
        print('result',k,info.get('E2_Ha'),info.get('shape_control_trace'),info.get('price'),flush=True)

if __name__=='__main__':main()
