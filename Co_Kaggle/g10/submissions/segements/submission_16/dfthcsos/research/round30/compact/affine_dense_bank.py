"""Dense shared Givens programs for fixed FeMoCo: span and exact cost before fitting."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,norm,qr
from dfthcsos.verify import load_inputs
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target,quantize
from pair_geometry_price import census,emit,FIRST,FINAL
from envelope import LAM_FLOOR

S14_PIN='14d5cc25eb3bf82a9ccb87c811db28d127bef6d28697dd190dc1e875de3bfe69'
TEACHER_PIN='0f54780f42093cbbe863ffba5f5b0d6e542b867657d79ea822bed11128e42f92'
SHAPE=(16,32,20)
BITS=5

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def decode(words,edges,bits=BITS):
    return reconstruct_u_vectors(words/(1<<(bits-1)),edges)

def span_bound(H,F,rank):
    # A full economic QR grants extra directions in case of dependent words.
    # This can only weaken (never strengthen) the certificate.
    Q=qr(F.T,mode='economic',check_finite=False)[0]
    X=Q.T@(H@Q)
    s=float(np.vdot(H,H))
    inside=float(np.vdot(X,X))
    vals=eigh((X+X.T)*.5,eigvals_only=True,check_finite=False)
    pp=np.maximum(vals,0.)
    loss=np.sqrt(max(0.,s-inside))
    tagged=np.sqrt(max(0.,s-np.square(pp[-min(rank,len(pp)):]).sum()))
    # Round-off safety margin is far smaller than the rejection gaps.
    arithmetic_slack=8.e-12*max(s,1.)
    return dict(word_rows=len(F), optimistic_span_columns=len(Q.T),
                span_containment_residual=float(norm(F.T-Q@(Q.T@F.T))),
                unmatched_span_floor_Ha=float(np.sqrt(max(0.,loss**2-arithmetic_slack))),
                matched_PSD_rank=rank,rank_and_span_floor_Ha=float(np.sqrt(max(0.,tagged**2-arithmetic_slack))),
                arithmetic_slack_Ha_squared=arithmetic_slack)

def counts(words,u):
    act=np.count_nonzero(abs(u)>1.e-10,axis=1)
    return dict(word_sparsity={'nonzero_angles':int(np.count_nonzero(words)),
                'unique_word_rows':len(np.unique(words,axis=0))},
                physical_support_median=float(np.median(act)),physical_support_min=int(act.min()),
                physical_support_max=int(act.max()),support_ge32=int((act>=32).sum()),
                support_ge64=int((act>=64).sum()))

def grow_cube(base, generators):
    table=base[None,:].copy()
    for g in generators:table=np.concatenate((table, table^g[None,:]))
    return table

def packed_code(words):
    return np.packbits(((words[...,None]>>np.arange(BITS))&1).astype(bool),axis=None,
                       bitorder='little').tobytes()

def valid_direction(table,base,anchor):
    g=base^anchor
    # In binary code arithmetic, a new g only has to avoid the present span.
    return not np.any(np.all(table==(base^g)[None,:],axis=1))

def affinity(table,pair,edges,V,scale):
    X=pair.feature(decode(table,edges))@V
    X*=scale[None,:]
    cov=(X.T@X)/len(X)
    # The proxy rewards response in different FeMoCo eigenmodes instead of
    # repeatedly rewarding the dominant molecular density mode.
    mat=np.eye(len(cov))+(len(X)**.33)*cov
    return float(np.linalg.slogdet(mat)[1])

def learned_cube(pool,pair,edges,V,scale,rng,anchors=12):
    base=pool[0].copy()
    tt=base[None,:]
    ids=[0]
    trail=[]
    gen=[]
    for step in range(9):
        ok=np.array([i for i in range(1,len(pool)) if valid_direction(tt,base,pool[i])])
        # Always include the first few pivoted teacher anchors. Other offers
        # are sample-diversified across the same finite selected dense bank.
        screen=list(ok[:min(4,len(ok))])
        if len(ok)>len(screen):
            screen+=rng.choice(ok[len(screen):],min(anchors-len(screen),len(ok)-len(screen)),
                               replace=False).tolist()
        seen=[]
        for i in screen:
            bump=base^pool[i]
            rows=np.concatenate((tt,tt^bump[None,:]))
            a=affinity(rows,pair,edges,V,scale)
            seen.append((a,int(i),rows,bump))
        score,i,tt,g=max(seen,key=lambda k:k[0])
        ids.append(i);gen.append(g)
        trail.append(dict(step=step+1,rows=len(tt),score=score,offers=[(c,j) for c,j,_,_ in seen],chosen=i))
        print('cube stage',step+1,len(tt),score,i,flush=True)
    np.testing.assert_array_equal(tt,grow_cube(base,gen))
    return tt,dict(base_sha256=hashlib.sha256(packed_code(base)).hexdigest(),anchor_indices=ids,stages=trail)

def naive_cube(pool):
    base=pool[0];tt=base[None,:];gen=[];ids=[0]
    for i in range(1,len(pool)):
        if valid_direction(tt,base,pool[i]):
            g=base^pool[i];gen.append(g);ids.append(i)
            tt=np.concatenate((tt,tt^g[None,:]))
        if len(gen)==9:break
    assert len(tt)==512
    return tt,dict(anchor_indices=ids)

def dense_inputs(H,pair,teach,edges,V,vals):
    u=decode(teach['actual'][pair.n:],edges,int(teach['bits']))
    if 'u' in teach:
        np.testing.assert_allclose(abs(np.sum(u*teach['u'].reshape(u.shape),axis=1)),1.,atol=6.e-13,rtol=0.)
    ww,uu=quantize(u,edges,BITS)
    # Treat a duplicated physical ray (including a global sign gauge) once.
    F=pair.feature(uu)
    ids=np.unique(np.round(F,12),axis=0,return_index=True)[1]
    ids.sort()
    ff=F[ids];word=ww[ids];phys=uu[ids]
    a=np.sqrt(np.square((ff@V)*np.sqrt(np.maximum(vals,0.))[None,:]).sum(axis=1))
    importance=(a/np.max(a))**.35
    _,pivot=qr(ff.T*np.maximum(.10,importance)[None,:],mode='r',pivoting=True,check_finite=False)
    idx=pivot[:512]
    assert len(idx)==512
    bank=word[idx]
    broad=np.flatnonzero((abs(phys[idx])>1.e-10).sum(axis=1)>=32)
    assert len(broad)>=32
    # Prioritize genuinely dense molecular anchors but retain single-chart
    # identity. Order is the same weighted pivot order as the unrouted arm.
    return bank,bank[broad[:min(120,len(broad))]],dict(unique_teaching_rays=len(ids),
                 dense_priority_anchors=len(broad),source_effective_bits=int(teach['bits']))

def real_onebody(orig,edges):
    h=orig.ref['h1_thc']-(orig.ref['electrons']/2)*orig.S+orig.beta_1*np.eye(orig.num_orbitals)
    _,V=eigh(h,check_finite=False)
    return quantize(V.T,edges,BITS)[0]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('teacher',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--emit',choices=['none','guided','teacher','affine-first'],default='guided')
    p.add_argument('--offers',type=int,default=10)
    p.add_argument('--mode-dim',type=int,default=36)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    assert sha(a.s14)==S14_PIN and sha(a.teacher)==TEACHER_PIN
    H,pair,_=read_target(a.s14)
    orig=load_inputs(a.s14)
    teach=dict(np.load(a.teacher,allow_pickle=False));edges=teach['tree_edges']
    one=real_onebody(orig,edges)
    norm2=float(np.vdot(H,H))
    vals,V=eigh(H,subset_by_index=(len(H)-320,len(H)-1),check_finite=False)
    unrestr=float(np.sqrt(max(0.,norm2-np.square(np.maximum(vals,0.)).sum()-8.e-12*max(norm2,1.))))
    # Construct range/projection proxies from top molecular modes only;
    # every certified error below uses the full target.
    vals=vals[-a.mode_dim:];V=V[:,-a.mode_dim:]
    scale=np.sqrt(np.maximum(vals,1.e-14))
    scale/=np.sqrt(np.mean(scale*scale))
    direct,anchors,info=dense_inputs(H,pair,teach,edges,V,vals)
    print('teacher bank',info,'unrestricted rank 320 floor',unrestr,flush=True)
    guided,guide=learned_cube(anchors,pair,edges,V,scale,np.random.default_rng(301481),a.offers)
    naive,zero=naive_cube(anchors)
    rec=dict(scope=__doc__,s14_sha256=S14_PIN,teacher_sha256=TEACHER_PIN,
             shape=SHAPE,bits=BITS,onebody_word_scope='Fixed original one-body physical eigenspace at native W=0 across all arms; diagnostic only',
             round_resource=FIRST,final_resource=FINAL,physical_lambda_lower_bound=LAM_FLOOR,
             common_rank320_only_PSD_floor_Ha=unrestr,candidate_info=info,arms={})
    for arm,words,probes in [('guided',guided,guide),('affine-first',naive,zero),('teacher',direct,{})]:
        u=decode(words,edges)
        room=span_bound(H,pair.feature(u),SHAPE[0]*SHAPE[2])
        shape=counts(words,u)
        valid=room['rank_and_span_floor_Ha']<=.020
        tab=np.concatenate((one,words))
        bills=census(tab,BITS,SHAPE)
        assert bills
        best=bills[0]
        record=dict(**shape,**room,probes=probes,cheapest=best,exact_layouts_considered=len(bills),
                    rejects_by_span=not valid,admitted_floor_lambda=best['lambda_cap_final']>=LAM_FLOOR,
                    admitted_scenario52=best['lambda_cap_final']>=52.)
        if arm==a.emit:
            # Use zero rational coefficients only to query the invariant
            # official resource API. Do not label its E2 as a model result.
            dd=dict(u=u.reshape(*SHAPE[:2],pair.n),w=np.zeros(SHAPE),bits=np.array(BITS),
                    actual=tab,tree_edges=edges,H1_I=orig.params['H1_I'],Hsym_lower=orig.params['Hsym_lower'])
            np.savez_compressed(a.out/f'{arm}-resource-skeleton.npz',**dd)
            record['emitted']=emit(dd,best,a.out/f'{arm}-lookup')
            record['resource_skeleton_sha256']=sha(a.out/f'{arm}-resource-skeleton.npz')
        rec['arms'][arm]=record
        (a.out/'receipt.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
        print(arm,'rank+span',room['rank_and_span_floor_Ha'],'T',best['angle_T_pass'],
              'Q',best['angle_width'],best['total_Q'],'lambda_cap',best['lambda_cap_final'],
              'current_global_support',shape['physical_support_median'],flush=True)
    assert all(v['rejects_by_span'] for v in rec['arms'].values()), 'One chart survived; advance it before making a rejection claim.'

if __name__=='__main__':main()
