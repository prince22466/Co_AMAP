"""Co-fit high-address low-bit offsets with original FeMoCo Gram; fixed K0."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.verify import evaluate_words
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target,fit_block
from compact_cofit import first_words,admissible
from compact_integer import group_value_gradient
from early_templates import nearest_builder
from window_templates import resource_rows

def optim(t,pair,edges,bits,saved,mask,control_count):
    n=pair.n
    words0=saved["words"]; w0=saved["w"]; tab0=saved["templates"]
    r,b,c=w0.shape
    flat0=words0.reshape(-1,n-1)
    scale=1<<(bits-1); m=2*scale; arc=np.pi/scale
    assert mask in (3,7) and mask<scale//2
    assert np.all(tab0==tab0[(np.arange(len(tab0))//64)*64])
    allowed=np.flatnonzero(admissible(np.arange(m),bits))
    q=np.arange(m);d=abs(q[:,None]-allowed)
    near=allowed[np.where((allowed[None,:]&mask)==np.arange(mask+1)[:,None,None],
                          np.minimum(d,m-d)[None,:,:],m).argmin(axis=2)]
    arms={}
    for name in ("control","adapt"):
        words=flat0.copy(); w=w0.copy(); tab=tab0.copy()
        uu=reconstruct_u_vectors(words/scale,edges).reshape(r,b,n)
        xx=w.transpose(0,2,1)@pair.feature(uu)
        residual=t.copy()
        for x in xx:residual-=x.T@x
        saved_error=float(np.linalg.norm(residual))
        gm=np.empty_like(words,dtype=float)
        for k in range(r):
            rr=slice(k*b,(k+1)*b)
            _,g=group_value_gradient(words[rr]*arc,pair,edges,w[k],
                                      residual+xx[k].T@xx[k])
            gm[rr]=g*arc
        vals=[]
        for start in range(0,len(tab),64):
            i=max(start,n)-n; stop=min(start+64,len(tab))-n
            if i>=stop:continue
            u=words[i:stop]
            for label in range(mask+1):
                change=(near[label,u]-u+scale)%m-scale
                score=np.sum(gm[i:stop]*change,axis=0)
                for col in np.argsort(score,kind="stable")[:12]:
                    if score[col]<0:vals.append((float(score[col]),start,int(col),label,i,stop))
        used=set(); accepted=[]
        for _,start,col,label,i,stop in sorted(vals)[:control_count]:
            if (start,col) in used:continue
            modified=words.copy()
            if name=="adapt":
                modified[i:stop,col]=near[label,modified[i:stop,col]]
            proposed=modified.copy()
            ww=w.copy(); newx=xx.copy()
            rs=residual.copy()
            for k in range(i//b,(stop-1)//b+1):
                rs+=newx[k].T@newx[k]
                rr=slice(k*b,(k+1)*b)
                vu=reconstruct_u_vectors(proposed[rr]/scale,edges)
                _,nw,x=fit_block(rs,pair.feature(vu),c)
                ww[k]=nw
                newx[k].fill(0);newx[k,:len(x)]=x
                rs-=x.T@x
            e2=float(np.linalg.norm(rs))
            if e2<saved_error-1e-10:
                if name=="adapt":tab[start:start+64,col]=label
                words,w,xx,residual=modified,ww,newx,rs
                saved_error=e2
                accepted.append(dict(start=start,column=col,label=label,error_2=e2))
                used.add((start,col))
        u=reconstruct_u_vectors(words/scale,edges).reshape(r,b,n)
        d,first=first_words(u,w,edges,bits)
        first=nearest_builder(tab,bits,mask)(first,edges,bits,None,np.arange(n))
        actual=np.concatenate((first,words))
        assert np.all(actual&mask==tab)
        exact=evaluate_words(d,actual,edges,bits)["error_2"]
        np.testing.assert_allclose(exact,saved_error,atol=2e-10)
        arms[name]=dict(error_2=exact,accepted=accepted,resources=resource_rows(actual,bits,w.shape,compile=True))
    return arms, (u, w, words.reshape(r,b,n-1), actual, tab)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--trials",type=int,default=32)
    p.add_argument("--archive",type=Path)
    a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    with np.load(a.seed,allow_pickle=False) as d:
        bits,mask=int(d["bits"]),int(d["mask"])
        result, (u,w,words,actual,tab) = optim(t,pair,edges,bits,d,mask,a.trials)
    if a.archive:
        np.savez_compressed(a.archive,u=u,w=w,bits=bits,words=words,tree_edges=edges,
                            actual=actual,templates=tab,mask=mask)
    a.out.write_text(json.dumps({"sha256_seed":hashlib.sha256(a.seed.read_bytes()).hexdigest(),
                                 "trials":a.trials,"arms":result},indent=2)+"\n")
    for k,data in result.items():
        print(k,data["error_2"],len(data["accepted"]),data["resources"][0]["angle_T_pass"])
