"""Independent material replay of a full freestanding spine/wedge profile."""
from pathlib import Path
from collections import defaultdict,Counter
import argparse,hashlib,json,math
import numpy as np
from ..ultra_318.strike import V20,verts,validate,intra
from ..ultra_58_crop.crop import BASE
from ..ultra_58_crossweave.receipt import audit as physical
from autoresearch.common.score_official import load_sides,score_from_lengths

G=3.e-7
SIDE_SHA='82b14f99d588757569c19df1f50dab70fbea953817cec546c862c59aeefcaac8'
HASH=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def unpack(m,t,x,y):
    u=(np.arange(m)-.5*(m-1))*(1+G)
    return np.c_[x+u*np.cos(t),y+u*np.sin(t),np.full(m,t)]
def material(r):
    L=r['L'];beta=r['beta']; x0=r['x0'];p=[unpack(r['k'],beta+np.pi/2,x0+j*(1+2*G)/np.cos(beta),L/2)
                                      for j in range(r['q'])]
    for key,idx in (('left',1),('right',0)):
        for s in r[key]:
            a=unpack(*s);a[:,idx]=L-a[:,idx]
            a[:,2]=(-a[:,2]) if idx==1 else np.pi-a[:,2]
            p.append(a)
    return np.concatenate(p)
def stack_count(rows):return sum(n for n,*_ in rows)
def axis_count(L,a,b):
    # Among horizontal upright shelves, the j-th row from top must
    # lie no higher than center L-.5-G-j(1+G). Rightmost width is
    # constrained at the lowest point of the shelf.
    result=0
    for j in range(math.ceil(L)):
        y=L-.5-G-j*(1+G)
        if y<.5+G-1e-12:break
        v=min(L-G,a+b*(y-.5)-G)
        result+=max(0,math.floor((v+1e-10)/(1+G)))
    return result
def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('root',type=Path)
    arg.add_argument('--controls-only',action='store_true')
    o=arg.parse_args();d=o.root
    assert HASH(Path('submission_13.csv'))==BASE
    assert HASH(Path('autoresearch/common/official_v20.ipynb'))==V20
    ss=Path('dotty_1/patch_splice/baseline_replay_1543/submission_details.csv')
    if not ss.exists():ss=d/'s13_details.csv'
    assert HASH(ss)==SIDE_SHA
    sides=load_sides(ss)
    score=score_from_lengths(sides)
    assert abs(score-22.077132078057012)<2.e-12
    def ref(n):return min(math.ceil(math.sqrt(n)),float(sides[n]) if sides[n] else math.inf)
    raw=d/'profiles.jsonl';raw2=d/'rails.jsonl'
    rows=[json.loads(z) for z in raw.read_text().splitlines()]
    assert len(rows)==180
    r2=[json.loads(z) for z in raw2.read_text().splitlines()] if raw2.exists() and not o.controls_only else []
    fingerprints=lambda p:(round(p['L'],8),p['q'],p['f'])
    pool={fingerprints(a):a for a in r2}
    assert not(len(r2) not in (0,24))
    W=defaultdict(list);SAT=[];got=[]
    bestImprovement=None
    def inspect(r):
        nonlocal bestImprovement
        P=material(r);V=verts(P).reshape(-1,2)
        L=r['L'];assert V.min()>2e-8 and V.max()<L-2e-8,(r['q'],L,V.min(),V.max())
        a=intra(P);assert a>2.e-8,(r['q'],L,a)
        SAT.append(float(a))
        s=np.max(np.ptp(V,axis=0));diff=ref(len(P))-s
        if bestImprovement is None or bestImprovement[0]<diff:bestImprovement=[float(diff),len(P),L,float(s),ref(len(P))]
        assert len(P)==r['physical'] and len(P)<=r['ceiling']
        return P,float(s),float(a)
    for r in rows:
        L=r['L'];b=np.tan(r['beta']);axis=r['q']*r['k']+sum(axis_count(L,a,b) for a in r['a'])
        assert axis==r['axis'],(axis,r['axis'],r['L'],r['q'],r['f'])
        P,s,g=inspect(r)
        old=r.copy();old['actual_side']=s;W[L].append(old)
        if fingerprints(r) in pool:
            t=pool[fingerprints(r)]
            z=r.copy();z['ceiling']=r['q']*r['k']+sum(max(t[e+'_upper'],stack_count(r[e])) for e in ('left','right'))
            for e in ('left','right'):
                if stack_count(t[e])>stack_count(r[e]):z[e]=t[e]
            z['physical']=z['q']*z['k']+stack_count(z['left'])+stack_count(z['right'])
            Q,s,g=inspect(z);z['actual_side']=s;z['rail']=True;W[L].append(z);got.append(z['physical']-r['physical'])
            # Verify raw rail materials too, even when axis/row beats them.
            rr=t.copy();rr['physical']=t['q']*t['k']+stack_count(t['left'])+stack_count(t['right'])
            rr['ceiling']=t['q']*t['k']+t['left_upper']+t['right_upper']
            inspect(rr)
    widths=[]
    for L,V in W.items():
        base=max(n for n in sides if ref(n)<=L)
        Q=max(V,key=lambda q:(q['physical'],-q['actual_side']))
        b,t=np.tan(Q['beta']),Q['beta']
        wedge_area=sum(L*(a+.5*b*L) if a>=0 else .5*max(0.,a+b*L)*max(0.,L+a/b) for a in Q['a'])
        widths.append(dict(side=L,baseline_capacity=base,best=Q['physical'],best_box_side=Q['actual_side'],
           shelf_cap=max(r['ceiling'] for r in V if not r.get('rail')),
           any_cap=max(r['ceiling'] for r in V),needed=base+1-Q['physical'],
           area_waste=L*L-Q['physical'],wedge_waste=wedge_area-Q['physical']+Q['k']*Q['q'],
           angles_deg=sorted(set(round(float(np.rad2deg(row[1]))%90,5) for e in ('left','right') for row in Q[e]))))
    # A four-parser receipt for the best .72 fractional width at each scale,
    # and nothing is offered/published. No physical search takes place.
    controls=[]
    out=d/'verified';out.mkdir(exist_ok=True)
    for L,V in W.items():
        if abs(L%1-.72)>.001:continue
        r=max(V,key=lambda q:(q['physical'],-q['actual_side']))
        p=material(r); z=validate(out,p,len(p),L)
        controls.append(physical(out/z['file'],L))
    R=dict(profiles=len(rows),rails=len(r2),actual_geometries=len(SAT),min_sat=min(SAT),
           side_surplus_maximum=bestImprovement,rail_delta_hist=dict(sorted(Counter(got).items())),
           rows_better_than_matched_common=sum(r['physical']>r['common'] for r in rows),
           width_table=widths,baseline=BASE,official=V20,baseline_sides_sha=SIDE_SHA,
           report_sha=HASH(raw),rail_sha=HASH(raw2) if r2 else None,four_routes=controls)
    (d/'audit.json').write_text(json.dumps(R,indent=2)+'\n')
    for r in widths:
        print(r['side'],r['best'],r['baseline_capacity'],r['any_cap'],r['needed'],r['angles_deg'],flush=True)
    print('same-count best',bestImprovement,'rail histogram',R['rail_delta_hist'],'guards',len(SAT),min(SAT),flush=True)
if __name__=='__main__':main()
