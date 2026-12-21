"""Price a dense shared tangent bank with an independently seeded center per group."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from dfthcsos.verify import load_inputs
from quantized_pursuit import read_target
from affine_dense_bank import (BITS,SHAPE,S14_PIN,TEACHER_PIN,affinity,counts,census,
    decode,dense_inputs,grow_cube,real_onebody,sha,span_bound,LAM_FLOOR)

def centers_for(gens, anchors):
    zero=np.zeros_like(anchors[0])
    subgroup=grow_cube(zero,gens)
    occupied=set()
    centers=[];ids=[]
    for j,c in enumerate(anchors):
        if c.tobytes() in occupied:continue
        tile=c[None,:]^subgroup
        assert not any(w.tobytes() in occupied for w in tile)
        occupied.update(w.tobytes() for w in tile)
        centers.append(tile)
        ids.append(j)
        if len(centers)==SHAPE[0]:break
    assert len(centers)==SHAPE[0]
    return np.concatenate(centers),ids

def tangent_candidates(anchors,edges):
    v=decode(anchors,edges)
    c=np.abs(v@v.T)
    i,j=np.triu_indices(len(v),1)
    diffs=anchors[i]^anchors[j]
    nonz=np.count_nonzero(diffs,axis=1)
    ok=np.flatnonzero((c[i,j]>.20)&(nonz>=7)&(nonz<=54))
    # Prefer physically nearby anchors while retaining a diverse atlas.
    q=ok[np.argsort(-c[i,j][ok],kind='stable')[:150]]
    if len(q)<12:q=np.argsort(-c[i,j],kind='stable')[:150]
    uniq=np.unique(diffs[q],axis=0,return_index=True)[1]
    sel=q[np.sort(uniq)]
    return diffs[sel], np.column_stack((i[sel],j[sel]))

def tangent_gens(anchors,edges,pair,V,scale,offers):
    pool,locations=tangent_candidates(anchors,edges)
    rng=np.random.default_rng(301982)
    current=[np.zeros_like(anchors[0])]
    gens=[]
    keep=[];tr=[]
    # Shared 5-bit local code; centers are reselected from the same weighted
    # teacher pivot for every layout. Proxy compares many centers jointly.
    for k in range(5):
        used={w.tobytes() for w in current}
        ok=np.array([i for i,w in enumerate(pool) if w.tobytes() not in used])
        nearby=ok[:3].tolist()
        extra=ok[3:]
        if len(extra):nearby+=rng.choice(extra,min(offers-3,len(extra)),replace=False).tolist()
        pref=None
        test=[]
        for i in nearby:
            codes,ix=centers_for([*gens,pool[i]],anchors)
            score=affinity(codes,pair,edges,V,scale)
            test.append(dict(pair=locations[i].tolist(),score=score))
            if pref is None or score>pref[0]:pref=(score,i,ix)
        score,i,ix=pref
        gens.append(pool[i]);keep.append(i)
        current=grow_cube(np.zeros_like(anchors[0]),gens)
        tr.append(dict(iter=k+1,score=score,teacher_pair=locations[i].tolist(),offers=test))
        print('tangent generation',k+1,score,locations[i].tolist(),flush=True)
    words,ids=centers_for(gens,anchors)
    return words,dict(teacher_center_indices=ids,trace=tr,templates=len(gens),
                      max_generator_nonzero_entries=int(np.count_nonzero(gens,axis=1).max()))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('teacher',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--offers',type=int,default=10)
    p.add_argument('--replay',type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    assert sha(a.s14)==S14_PIN and sha(a.teacher)==TEACHER_PIN
    H,pair,_=read_target(a.s14)
    orig=load_inputs(a.s14)
    d=dict(np.load(a.teacher,allow_pickle=False));edges=d['tree_edges']
    one=real_onebody(orig,edges)
    vals,V=eigh(H,subset_by_index=(len(H)-36,len(H)-1),check_finite=False)
    scale=np.sqrt(np.maximum(vals,1.e-14))
    scale/=np.sqrt(np.mean(scale*scale))
    direct,anchors,info=dense_inputs(H,pair,d,edges,V,vals)
    if a.replay:
        old=json.loads(a.replay.read_text())
        assert old['teacher_sha256']==TEACHER_PIN
        trace=old['search']
        tt=[k['teacher_pair'] for k in trace['trace']]
        gens=[anchors[i]^anchors[j] for i,j in tt]
        twob,ids=centers_for(gens,anchors)
        assert ids==trace['teacher_center_indices']
    else:
        twob,trace=tangent_gens(anchors,edges,pair,V,scale,a.offers)
    real=decode(twob,edges)
    b=span_bound(H,pair.feature(real),SHAPE[0]*SHAPE[2])
    c=counts(twob,real)
    layouts=census(np.concatenate((one,twob)),BITS,SHAPE)
    best=layouts[0]
    output=a.out/'resource-skeleton.npz'
    np.savez_compressed(output,u=real.reshape(*SHAPE[:2],pair.n),w=np.zeros(SHAPE),bits=np.array(BITS),
                actual=np.concatenate((one,twob)),tree_edges=edges,H1_I=orig.params['H1_I'],
                Hsym_lower=orig.params['Hsym_lower'])
    rec=dict(scope=__doc__,s14_sha256=S14_PIN,teacher_sha256=TEACHER_PIN,shape=SHAPE,bits=BITS,
             teacher_bank=info,certificate=b,statistics=c,search=trace,cheapest=best,resource_skeleton_sha256=sha(output),
             exact_static_layouts=len(layouts), resource_pass_floor_lambda=best['lambda_cap_final']>=LAM_FLOOR,
             resource_pass_lambda52=best['lambda_cap_final']>=52., substantial_chemistry_fit='Not run if necessary bound fails')
    (a.out/'receipt.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    print('piecewise exact census',b['rank_and_span_floor_Ha'],best['angle_T_pass'],
          best['angle_width'],best['total_Q'],best['lambda_cap_final'],c,flush=True)

if __name__=='__main__':main()
