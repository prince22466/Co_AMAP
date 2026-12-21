"""Resource-guarded completion of native FeMoCo b6 inactive Givens words."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import load_inputs, evaluate_words
from dead_branch_completion import dead_mask
from unlock_sixth import bill, emit

FULL=(1<<64)-1

def pack(a):
    n=len(a)
    p=np.zeros((((n+63)//64)*64,)+a.shape[1:],dtype=bool)
    p[:n]=a
    return np.packbits(p.transpose(1,2,0),axis=-1,bitorder="little").copy().view("<u8")

def gf2_rank(v):
    piv={}
    for x in v:
        while x:
            k=x.bit_length()-1
            if k not in piv:
                piv[k]=x;break
            x^=piv[k]
    return len(piv)

def canonical(x):
    return x^FULL if x&1 else x

def mixed_fee(cols):
    # Padding contains an all-zero high row. Removing per-high constants
    # (low address 0) identifies the quotient by pure address functions.
    # Mixed signatures span as in the actual quotient compiler. It keeps
    # first independent output columns in original register-bit order.
    piv={};fee=0
    for col in cols:
        r=[canonical(int(x)) for x in col]
        v=sum(x<<(64*i) for i,x in enumerate(r))
        while v:
            k=v.bit_length()-1
            if k not in piv:
                piv[k]=v
                fee+=(gf2_rank(r)+1)//2
                break
            v^=piv[k]
    return fee

def satisfy(rhs,allowed,x):
    """Choose one high-only XOR per row, requiring live-entry compatibility."""
    out=[]
    for y,a,o in zip(rhs,allowed,x,strict=True):
        mismatch=y^o
        fixed=FULL^a
        z=mismatch&fixed
        cand=[]
        if z==0: cand.append(mismatch)
        if z==fixed: cand.append(mismatch^FULL)
        if not cand:return None
        out.append(min(cand,key=lambda q:(q.bit_count(),q)))
    return tuple(out)

def linear_completion(d,ix,allow):
    """Solve for a linear combination of other outputs on all fixed entries."""
    cols=[m for m in range(len(d)) if m!=ix]
    old=tuple(int(x) for x in d[ix])
    allow=tuple(int(x) for x in allow)
    h=len(old)
    a=np.ascontiguousarray(d[cols],dtype="<u8")
    signs=np.unpackbits(a.view("u1"),axis=-1,bitorder="little").reshape(len(cols),h,64)
    mat=np.packbits(np.pad(signs.transpose(1,2,0),((0,0),(0,0),(0,64-len(cols)))),axis=-1,bitorder="little").copy().view("<u8")[...,0]
    piv={}
    for hi,(lock,values) in enumerate(zip(allow,old,strict=True)):
        fixed=FULL^lock
        if not fixed:continue
        ref=(fixed&-fixed).bit_length()-1
        refv=(values>>ref)&1
        row0=int(mat[hi,ref])
        fixed^=1<<ref
        while fixed:
            b=(fixed&-fixed).bit_length()-1
            fixed^=1<<b
            v=int(mat[hi,b])^row0
            y=((values>>b)&1)^refv
            while v:
                k=v.bit_length()-1
                if k not in piv:
                    piv[k]=(v,y)
                    break
                x,t=piv[k];v^=x;y^=t
            if not v and y:return None
    sol=0
    for k,(v,y) in sorted(piv.items()):
        if ((sol&v).bit_count()&1)!=y:sol|=1<<k
    best=np.zeros(h,dtype=np.uint64)
    for i,c in enumerate(cols):
        if (sol>>i)&1:best^=d[c]
    result=satisfy(tuple(map(int,best)),allow,old)
    assert result is not None
    return result

def low_rank_completions(d,ix,allow,max_offers):
    old=tuple(map(int,d[ix])); allow=tuple(map(int,allow))
    ref=list(dict.fromkeys(canonical(x) for x in old if canonical(x)))
    baseline=gf2_rank(canonical(x) for x in old)
    out={}
    for y in [()] + [(r,) for r in ref] + [(a,b,a^b) for i,a in enumerate(ref) for b in ref[:i]]:
        if len(y)>0 and baseline<2:continue
        if len(y)>1 and baseline<3:continue
        chosen=[]
        for o,a in zip(old,allow,strict=True):
            opt=[]
            for q in (0,)+y:
                c=satisfy((q,),(a,),(o,))
                if c is not None:opt.append(c[0])
            if not opt:break
            chosen.append(min(opt,key=lambda v:(v.bit_count(),v)))
        if len(chosen)<len(old) or not any(chosen):continue
        n=tuple(chosen)
        r=gf2_rank(canonical(o^x) for o,x in zip(old,n,strict=True))
        out[n]=(r,sum(z.bit_count() for z in n),n)
    return [f for _,_,f in sorted(out.values())[:max_offers]]

class Model:
    def __init__(self,t,dead,j):
        n,a=t.shape
        self.n,self.a,self.j=n,a,j
        self.k=(a+j-1)//j
        z=np.pad(t,((0,0),(0,self.k*j-a))).reshape(n,self.k,j)
        f=np.pad(dead,((0,0),(0,self.k*j-a))).reshape(n,self.k,j)
        bits=np.arange(6)
        self.x=pack(((z[...,None]>>bits)&1).astype(bool).reshape(n,self.k,j*6))
        self.f=pack(np.broadcast_to(f[...,None],f.shape+(6,)).reshape(n,self.k,j*6))
        self.fees=[self.fee(k) for k in range(self.k)]
    def delta(self,k):
        return self.x[k]^(self.x[k-1] if k else 0)
    def fee(self,k):
        return mixed_fee(self.delta(k))
    def words(self):
        x=np.ascontiguousarray(self.x,dtype="<u8")
        b=np.unpackbits(x.view("u1"),axis=-1,bitorder="little").transpose(2,0,1)
        return (b[:self.n].reshape(self.n,-1,6)[:,:self.a]@(1<<np.arange(6))).astype(np.int64)
    def step(self,k,ix,limit):
        d=self.delta(k)
        left=self.f[k-1,ix] if k else np.zeros(self.x.shape[-1],dtype=np.uint64)
        right=self.f[k,ix]
        u=left|right
        if not np.any(u) or not np.any(d[ix]):return False,False
        opts=low_rank_completions(d,ix,u,limit)
        lin=linear_completion(d,ix,u)
        if lin is not None and any(lin):opts=[lin]+opts
        if not opts:return False,False
        ks=[v for v in (k-1,k,k+1) if 0<=v<self.k]
        old_total=sum(self.fees[v] for v in ks)
        fee_best=old_total
        best=None
        before_l=self.x[k-1,ix].copy() if k else None
        before_r=self.x[k,ix].copy()
        for delta in dict.fromkeys(opts):
            q=np.array(delta,dtype=np.uint64)
            assert not np.any(q&~u)
            for prefer_left in (True,False) if k else (False,):
                l=q&(left if prefer_left else ~right)
                r=q^l
                assert not np.any(l&~left) and not np.any(r&~right)
                if k:self.x[k-1,ix]=before_l^l
                self.x[k,ix]=before_r^r
                fees=[self.fee(v) for v in ks]
                h=sum(fees)
                if h<fee_best:
                    fee_best=h;best=(l,r,fees)
        if best is None:
            if k:self.x[k-1,ix]=before_l
            self.x[k,ix]=before_r
        else:
            l,r,fees=best
            if k:self.x[k-1,ix]=before_l^l
            self.x[k,ix]=before_r^r
            for v,h in zip(ks,fees,strict=True):self.fees[v]=h
        return best is not None,lin is not None and any(lin)

def display(x):
    return {k:x[k] for k in ("angle_T_pass","angle_width","proxy_lambda52","cap_at_lambda52","cap_at_lambda_floor")}

def go(inp,out,rounds,limit,check,jlist):
    out.mkdir()
    with np.load(inp,allow_pickle=False) as dat:d=dict(dat)
    t=d["actual"];e=d["tree_edges"];w=d["w"];u=d["u"]
    assert int(d["bits"])==6 and (len(t)+63)//64 < (1<<((len(t)-1).bit_length()-6))
    dead=dead_mask(t,e,6)
    first=len(e)+1
    dead[:first]=False
    src=reconstruct_u_vectors(t/32,e)
    m=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                          Hsym_lower=np.zeros(first*(first+1)//2)))
    e2=evaluate_words(m,t,e,6)["error_2"]
    record=dict(archive_sha256=hashlib.sha256(inp.read_bytes()).hexdigest(),
       scope="Native FeMoCo b6 orbital-completion diagnostic, not official score",
       shape=w.shape,active_locked=int(t.size-dead.sum()),inactive_allowed=int(dead.sum()),
       original_error_2_ha=e2,layouts={})
    for j in jlist:
        old=bill(t,w.shape,(j,))[0]
        width=old["angle_width"]
        init=[]
        for method in ("native","zero","left","right"):
            a=t.copy()
            if method=="zero":a[dead]=0
            if method=="left":
                for c in range(1,len(e)):a[dead[:,c],c]=a[dead[:,c],c-1]
            if method=="right":
                for c in range(len(e)-2,-1,-1):a[dead[:,c],c]=a[dead[:,c],c+1]
            model=Model(a,dead,j)
            np.testing.assert_array_equal(model.words(),a)
            init.append((sum(model.fees),method,model))
        overhead=(old["angle_T_pass"]-init[0][0])//init[0][2].k
        for val,method,model in init:
            measured=bill(model.words(),w.shape,(j,))[0]["angle_T_pass"]
            assert val+overhead*model.k==measured, (j,method,val,overhead,measured)
        fee,tag,model=min(init,key=lambda r:r[:2])
        trace=[]
        walk=[(k,i) for k in range(model.k) for i in range(j*6)]
        for sweep in range(rounds):
            accepted=linear=0
            for k,ix in (walk if sweep%2==0 else reversed(walk)):
                imp,lin=model.step(k,ix,limit);accepted+=imp;linear+=lin
            d1=dict(sweep=sweep+1,accepted=accepted,linear_opportunities=linear,
                    predicted_T=int(sum(model.fees)+overhead*model.k))
            trace.append(d1); print(j,tag,d1,flush=True)
            if accepted==0:break
        a=model.words()
        assert np.all((a==t)|dead)
        np.testing.assert_array_equal(a[:first],t[:first])
        after=reconstruct_u_vectors(a/32,e)
        np.testing.assert_allclose(after,src,rtol=0.,atol=2e-14)
        err=evaluate_words(m,a,e,6)["error_2"]
        np.testing.assert_allclose(e2,err,rtol=0.,atol=2e-13)
        final=bill(a,w.shape,(j,))[0]
        assert final["angle_T_pass"]==sum(model.fees)+overhead*model.k
        assert final["angle_width"]==width
        circuit=out/f"exact-j{j}"
        vals=emit(a,final,circuit,check)
        path=out/f"diagnostic-j{j}.npz"
        contents=dict(d,actual=a,words=a[first:].reshape(d["words"].shape))
        if "templates" in contents:
            contents["templates"]=a&int(contents["mask"])
        np.savez_compressed(path,**contents)
        record["layouts"][str(j)]=dict(
             before=display(old),after=display(final),trace=trace,
             initializations={n:int(s+overhead*x.k) for s,n,x in init},
             chosen_initialization=tag,moved_words=int(np.count_nonzero(a^t)),observed_batches=vals,
             decoded_max_abs_delta=float(np.max(abs(src-after))),error_2_ha=err,
             lookup_exact="PASS" if check else "not_run",
             output_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (out/"receipt.json").write_text(json.dumps(record,indent=2)+"\n")
        print(j,display(old),display(final),e2,err,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--rounds",type=int,default=5);p.add_argument("--offers",type=int,default=4)
    p.add_argument("--js",type=int,nargs="+",default=[7,8])
    p.add_argument("--check",action="store_true")
    a=p.parse_args();go(a.archive,a.out,a.rounds,a.offers,a.check,a.js)
