"""Static swept-hull SAT cross-check, endpoint metric replay and matched tally."""
import gzip
import hashlib
import json
import sys
from pathlib import Path
from collections import Counter
from decimal import Decimal
import numpy as np
from fault import Cross, expand, control, half, read, group, verify

def hull_clearance(c, start, end):
    # A translated square sweeps a convex hexagon. Its edge normals are the
    # square's two axes and the direction perpendicular to translation.
    # Combine with the stationary square's two axes. Project the entire swept
    # hexagon via midpoint +/- square radius +/- projected half segment.
    move=end-start
    h=c.U@move
    gap=abs(c.d0+c.U@((start+end)/2))-c.H-.5*abs(h)
    if np.linalg.norm(move)>1e-15:
        u=np.array([-move[1],move[0]])/np.linalg.norm(move);a=np.arctan2(u[1],u[0])
        radius=half(c.p[c.i,2]-a)+half(c.p[c.j,2]-a)
        d=((c.p[c.i,:2]-c.p[c.j,:2]+(start+end)/2)@u)
        gap=np.c_[gap,abs(d)-radius]
    return float(gap.max(axis=1).min())

def cross_tests():
    v=np.array([4.,0.]);zero=np.zeros(2);c=Cross(np.array([[0.,0.,0.],[2.,0.,0.]]),np.array([True,False]))
    assert c.clearance(zero).min()>.99 and c.clearance(v).min()>.99
    assert abs(c.stop(zero,v)-.25)<1e-6 and hull_clearance(c,zero,v)<-.99
    rng=np.random.default_rng(1282);clear=hit=0
    for _ in range(120):
        p=rng.uniform(-2,2,(4,3));v=rng.uniform(-3,3,2);c=Cross(p,np.array([True,True,False,False]))
        gap=hull_clearance(c,zero,v)
        assert abs(gap)>1e-6
        if gap>0:
            clear+=1;assert c.stop(zero,v)==1.
        else:
            hit+=1;assert c.stop(zero,v)<1.
    return {'hand_crossing_stops_at':.25,'random_clear':clear,'random_crossing':hit}

def check(src,out):
    tests=cross_tests()
    runs=json.loads(gzip.decompress((out/'runs.json.gz').read_bytes()))
    summary=json.loads((out/'summary.json').read_text()); ctr=json.loads((out/'control.json').read_text())
    p=expand(read(src,[51])[51]);source=verify(group(src,51),51);assert source==summary['source']
    assert hashlib.sha256(src.read_bytes()).hexdigest()==summary['source_sha256']
    all_trials=[];mingap=1e9;tested=0;paired=Counter();keys={}
    for cut in runs:
        deg=cut['deg'];v=np.array([np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))]);u=np.array([-v[1],v[0]])
        c=Cross(p,p[:,:2]@v>cut['cut']);no=None
        for r in cut['trials']:
            a=np.asarray(r['opened']);b=a+r['slip']*u;z=np.asarray(r['offset'])
            for x,y in [(np.zeros(2),a),(a,b),(b,z)]:
                gap=hull_clearance(c,x,y);mingap=min(mingap,gap);tested+=1;assert gap> -1e-11
            if r.get('metric_status')!='three_route_ok':continue
            val=Decimal(r['measured_side'])
            if r['slip']==0:no=val
            else:
                d=val-no
                paired['better' if d < -Decimal('1e-8') else 'worse' if d>Decimal('1e-8') else 'same']+=1
            all_trials.append(r)
    for name,r in summary['results'].items():
        bb=(out/f'n51_{name}.csv').read_bytes(); assert hashlib.sha256(bb).hexdigest()==r['sha256'] and verify(bb,51)==r['v20']
    for name,tag in [('start','source'),('no_slip','no_slip'),('exchange','one_step_exchange')]:
        bb=(out/f'control_{name}.csv').read_bytes();target=ctr[tag] if tag=='source' else ctr[tag]['v20'];assert verify(bb,ctr['n'])==target
    cp,cm,cv=control(ctr['height_profile'],slide=ctr['initial_lateral_offset']);c=Cross(cp,cm);cg=[]
    for tag in ['no_slip','one_step_exchange']:
        r=ctr[tag];a=np.array(r['opened']);b=a+r['slip']*np.array([-cv[1],cv[0]]);z=np.array(r['offset'])
        cg.extend(hull_clearance(c,x,y) for x,y in [(np.zeros(2),a),(a,b),(b,z)])
    assert min(cg)> -1e-11
    ex=[r for r in all_trials if r['slip']!=0]
    result=dict(interval_vs_hull=tests,real_segments=tested,min_swept_hull_clearance=mingap,min_control_swept_hull_clearance=min(cg), all_v20_valid=len(all_trials), precision_polished=sum(r['precision_refit_attempted'] for r in all_trials),exchanged=len(ex),new_contact=sum(r['new_contact_pairs']>0 for r in ex),persistent_new_vs_no_slip=sum(r['persistent_new_pair_vs_source_and_no_slip']>0 for r in ex),matched_within_1e_8=dict(paired),strict_wins=sum(r['strict_gain'] for r in all_trials))
    (out/'checks.json').write_text(json.dumps(result,indent=2));print('checks',result)
if __name__=='__main__':check(*map(Path,sys.argv[1:3]))
