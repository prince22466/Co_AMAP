"""FeMoCo E2 only. Fit grouped PSD factors with encoded seven-bit angles on every forward pass.

The straight-through angle gradient is a surrogate. Its smooth extension (not the
discontinuous integer quantizer) is checked against finite differences. No scoring,
one-body fit, bound on other dictionaries, or binary submission is implied.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def rotations(words, edges):
    """Continuous word units. For a tree each child is untouched until encountered."""
    if len(set(edges[:, 1])) != len(edges) or 0 in edges[:, 1]:
        raise ValueError("not a root-0 tree")
    rootset = {0}
    k = np.pi/64
    cs = np.cos(words*k)
    sn = np.sin(words*k)
    rows = np.zeros((len(words),len(edges)+1))
    rows[:,0] = 1.
    amp = np.empty_like(cs)
    for t,(p,c) in enumerate(edges):
        if p not in rootset or c in rootset:
            raise ValueError("unordered tree")
        rootset.add(c)
        amp[:,t] = rows[:,p]
        rows[:,p] = amp[:,t]*cs[:,t]
        rows[:,c] = amp[:,t]*sn[:,t]
    return rows,(amp,cs,sn)


def reverse(grad,cache,edges):
    amp,cs,sn = cache
    dq = np.empty_like(amp)
    g = grad.copy()
    for t in range(len(edges)-1,-1,-1):
        p,c=edges[t]
        dq[:,t] = (np.pi/64)*amp[:,t]*(g[:,c]*cs[:,t]-g[:,p]*sn[:,t])
        g[:,p] = g[:,p]*cs[:,t]+g[:,c]*sn[:,t]
    return dq


def quantize(z):
    return np.rint(z).astype(np.int64)%128


def step(x,g,m,v,n,lr):
    m *= .9
    m += .1*g
    v *= .999
    v += .001*g*g
    x -= lr*(m/(1-.9**n))/(np.sqrt(v/(1-.999**n))+1e-8)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--research',type=Path,required=True)
    a.add_argument('--verifier',type=Path,required=True)
    a.add_argument('--input',type=Path,required=True)
    a.add_argument('--orbitals',type=Path,required=True)
    a.add_argument('--iterations',type=int,default=300)
    a.add_argument('--sweeps',type=int,default=20)
    a.add_argument('--angle-lr',type=float,default=.10)
    a.add_argument('--weight-lr',type=float,default=.001)
    a.add_argument('--freeze-words',action='store_true')
    a.add_argument('--output',type=Path,required=True)
    a.add_argument('--save-local',type=Path)
    opt=a.parse_args()
    sys.path[:0]=[str((opt.research/'round07').resolve()),str((opt.research/'round06').resolve()),
                  str(opt.verifier.resolve().parent)]
    from grouped_train import Model, orthonormalize_groups, pack_orbitals,project_initial
    from span_postcheck import angles_on_tree
    from dfthcsos.verify import load_inputs
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    inp = load_inputs(opt.input)
    u=np.load(opt.orbitals,allow_pickle=False)
    if u.shape!=(18,63,76) or inp.num_orbitals!=76 or not np.isfinite(u).all():
        raise ValueError("expected compact real 18x63x76 FeMoCo seed")
    r,b,n=u.shape
    c=23
    u=u.reshape(-1,n)
    u=u/np.linalg.norm(u,axis=1,keepdims=True)
    with np.load(opt.input,allow_pickle=False) as archive:
        edges=archive['tree_edges']
    rawangles=angles_on_tree(u,edges)*64
    # Start centered on the *encoded* baseline to avoid unreported sub-word prior.
    z=quantize(rawangles).astype(float)
    start_words=quantize(z)
    uq,cache=rotations(start_words,edges)
    token_error=float(np.max(np.abs(uq-reconstruct_u_vectors(start_words/64.,edges))))
    if token_error>1e-13: raise ValueError("Mismatch with official word decoder")
    p,q=np.tril_indices(n)
    scale=np.where(p==q,1.,np.sqrt(2.))
    target=inp.ref["tei"][p[:,None],q[:,None],p[None,:],q[None,:]]*scale[:,None]*scale[None,:]
    I,S=(p==q).astype(float),inp.S[p,q]*scale
    target+=.5*(np.outer(I,S)+np.outer(S,I))
    K,frames=orthonormalize_groups(pack_orbitals(uq.reshape(r,b,n),p,q,scale))
    w,signs,itrace=project_initial(target,frames,c,opt.sweeps,False)
    assert np.all(signs==1)
    model=Model(target,K,signs,n,p,q,scale)
    rng=np.random.default_rng(20261223)
    def f(words,w):
        ur,cache=rotations(words,edges)
        return model.objective(np.r_[ur.ravel(),w.ravel()]),cache
    (val0,g),cache0=f(start_words,w)
    dq=reverse(g[:model.u_size].reshape(-1,n),cache0,edges)
    probes={}
    for name,obj,grad in [('angle',z,dq),('weight',w,g[model.u_size:].reshape(w.shape))]:
        d=rng.normal(size=obj.shape);d/=np.linalg.norm(d)
        eps=2e-4
        def fe(sign):
            return f(start_words+(eps*sign*d if name=='angle' else 0),
                     w+(eps*sign*d if name=='weight' else 0))[0][0]
        fd=(fe(1)-fe(-1))/(2*eps)
        an=np.sum(d*grad)
        probes[name]={'finite_difference':fd,'analytic':an,'abs_error':abs(fd-an)}
        if abs(fd-an)>2e-6: raise ValueError(probes)
    report={'shape':[r,b,c],'precision_bits':7,
      'orbitals_sha256':hashlib.sha256(opt.orbitals.read_bytes()).hexdigest(),
      'initialization':'round inverse-tree angles; conditioned per-group PSD rank-23 weight fit',
      'weight_parameterization':'within-group W W^T; no negative channels or cross-group terms',
      'word_gradient':'STE with differentiable ordered Givens extension in word units',
      'angle_gradient_check_scope':'smooth network evaluated at encoded words, not derivative of rounding',
      'mode':'fixed words' if opt.freeze_words else 'hard-forward STE',
      'official_decoder_max_abs':token_error,'gradient_check':probes,'initial_sweeps':itrace,
      'steps':opt.iterations,'sweeps':opt.sweeps,'angle_lr':opt.angle_lr,'weight_lr':opt.weight_lr,
      'checkpoint_history':[],'threshold_ha':.02}
    mz=np.zeros_like(z); vz=mz.copy(); mw=np.zeros_like(w); vw=mw.copy()
    best=np.inf
    best_step=0
    for i in range(opt.iterations+1):
        words=quantize(z)
        ur,cache=rotations(words,edges)
        flat=np.r_[ur.ravel(),w.ravel()]
        val,gr=model.objective(flat)
        if val<0: raise ValueError("unexpected negative squared objective")
        e2=np.sqrt(val)
        checkpoint=(i in (0,1,5,10) or i%25==0 or i==opt.iterations)
        if e2<best or checkpoint:
            if checkpoint or i==opt.iterations:
                dec=reconstruct_u_vectors(words/64.,edges)
                de=float(np.max(np.abs(dec-ur)))
                verified=model.achieved(np.r_[dec.ravel(),w.ravel()])
                if abs(verified-e2)>1e-7 or de>1e-13: raise RuntimeError("word E2 mismatch")
                record={'step':i,'achieved_grouped_quantized_E2_ha':verified,
                        'codes_different_from_initial':int(np.sum(words!=start_words)),
                        'official_decoder_max_abs':de}
                report['checkpoint_history'].append(record)
                print(record,flush=True)
            if e2<best:
                best=e2; best_step=i; bestw=w.copy(); bestcodes=words.copy()
        if checkpoint:
            report['best_step']=best_step
            report['best_fast_E2_ha']=float(best)
            opt.output.write_text(json.dumps(report,indent=2)+'\n')
        if i==opt.iterations: break
        # Cosine anneal toward modest late code motion; continuous weights
        # use the same schedule in the frozen-code control.
        lr=.2+.8*np.cos(np.pi*.5*i/opt.iterations)**2
        if not opt.freeze_words:
            gz=reverse(gr[:model.u_size].reshape(-1,n),cache,edges)
            step(z,gz,mz,vz,i+1,opt.angle_lr*lr)
        step(w,gr[model.u_size:].reshape(w.shape),mw,vw,i+1,opt.weight_lr*lr)
    rec=reconstruct_u_vectors(bestcodes/64.,edges)
    verified=model.achieved(np.r_[rec.ravel(),bestw.ravel()])
    if abs(verified-best)>1e-7: raise RuntimeError("final check mismatch")
    report.update(best_grouped_PSD_word_E2_ha=verified,
       best_codes_different_from_initial=int(np.sum(bestcodes!=start_words)),
       best_word_sha256=hashlib.sha256(bestcodes.astype(np.uint8).tobytes()).hexdigest())
    opt.output.write_text(json.dumps(report,indent=2)+'\n')
    if opt.save_local is not None:
        np.savez(opt.save_local,words=bestcodes.astype(np.uint8),
                 coefficients=K.transpose(0,2,1)@bestw,tree_edges=edges)


if __name__=='__main__': main()
