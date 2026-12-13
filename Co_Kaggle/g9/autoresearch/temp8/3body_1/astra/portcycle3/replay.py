"""Exact rational contact control and actual pinned CSV transport comparison."""
import csv, io, json, os, sys, hashlib
from fractions import Fraction as Q
from pathlib import Path
import mpmath as mp
import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle
from decoder import predict, representative
mp.mp.dps=100
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else None
def emit(name,data):
    if ROOT is not None: (ROOT/name).write_bytes(data)
    return hashlib.sha256(data).hexdigest()
def plus(x,y): return tuple(a+b for a,b in zip(x,y))
def delta(x,y): return tuple(a-b for a,b in zip(x,y))
def scale(x,s): return tuple(a*s for a in x)
def dot(x,y): return sum(a*b for a,b in zip(x,y))
def vlen(x):
    a=dot(x,x);num,den=__import__('math').isqrt(a.numerator),__import__('math').isqrt(a.denominator)
    assert Q(num*num,den*den)==a
    return Q(num,den)
def rational(v): return [str(x) for x in v]
def spans(x): return [rational(i) for i in x]
def mids(x): return [sum(i)/2 for i in x]
def dec(x): return mp.mpf(x.numerator)/x.denominator
def b64(q):
    l=(64*q).__floor__()
    return (Q(l,64),Q(l+1,64))
def hull(v):
    return max(max(p[a] for p in v)-min(p[a] for p in v) for a in (0,1))
def orient(starts):
    ret=[]
    for i,p in enumerate(starts):
        g=delta(starts[(i+1)%3],p);l=vlen(g);ret.append((scale(g,1/l),l))
    return list(zip(*ret))
def score(B):
    status={}
    for mode in ('literal','round_trip','default'):
        if mode=='literal': rows=list(csv.DictReader(io.StringIO(B.decode())))
        else: rows=pd.read_csv(io.BytesIO(B),float_precision=None if mode=='default' else mode).astype(str).to_dict('records')
        _,_,side,why=evaluate_single_puzzle(3,rows)
        status[mode]={'side':side,'reason':why}
    return status
def physical(name,starts,tangents):
    corners=[];centers=[];angles=[];margins=[]
    for p,t in zip(starts,tangents):
        n=(t[1],-t[0]) # outward into physical unit square
        assert dot(n,n)==1 and dot(t,t)==1 and dot(t,n)==0
        v=[p,plus(p,t),plus(plus(p,t),n),plus(p,n)]
        corners.append(v);centers.append(scale(plus(v[0],v[2]),Q(1,2)))
        angles.append(mp.atan2(dec(t[1]),dec(t[0])))
    # Current square stays in nonpositive inward half-plane, next square in
    # nonnegative half-plane; their only common point is its start corner.
    for i in range(3):
        j=(i+1)%3;t=tangents[i];inward=(-t[1],t[0])
        a=[dot(delta(v,starts[i]),inward) for v in corners[i]]
        b=[dot(delta(v,starts[i]),inward) for v in corners[j]]
        assert max(a)==min(b)==0 and b.count(Q(0))==1
        port=dot(delta(starts[j],starts[i]),t);assert 0<port<1
        margins.append(min(x for x in b if x>0))
    L=hull(sum(corners,[])); result={'exact_rational_side':str(L),'noncontact_corner_separations':rational(margins)}
    for stage,h in [('raw',Q(1)),('guarded',Q(1)+Q(1,10**12))]:
        s=io.StringIO();w=csv.writer(s,lineterminator='\n');w.writerow(['id','n','square_id','x','y','angle'])
        for i,(c,a) in enumerate(zip(centers,angles)):
            w.writerow([i,3,i,*[mp.nstr(dec(q*h),58) for q in c],mp.nstr(a,58)])
        B=s.getvalue().encode();metrics=score(B)
        if stage=='guarded':
            assert all(x['reason']=='ok' and abs(mp.mpf(x['side'])-dec(L))<mp.mpf('5e-12') for x in metrics.values())
        result[stage]={'sha256':emit(name+'_'+stage+'.csv',B),'v20':metrics}
    return result
def run():
    data={};alltruth=[];results={};common=None
    for name,k in [('first',16),('second',20)]:
        starts=[(Q(x,k),Q(y,k)) for x,y in [(0,0),(14,0),(5,12)]]
        tangents,truth=orient(starts);ns=[(-t[1],t[0]) for t in tangents]
        if common is not None: assert ns==common
        common=ns;ab=b64(truth[0])
        ni=predict(ns); pi=predict(ns,ab)
        for t,(a,b) in zip(truth,pi):assert a<=t<=b
        predstarts=representative(ns,pi)
        dts,dlens=orient(predstarts);assert tuple(dts)==tuple(tangents) and tuple(dlens)==tuple(mids(pi))
        data[name]={'AB_bin':rational(ab),'port_intervals_AB_BC_CA':spans(pi),
                    'true_AB_BC_CA_validation_only':rational(truth),'decoded_midpoint_ports':rational(dlens),
                    'hidden_abs_errors_BC_CA':rational([abs(u-v) for u,v in zip(dlens[1:],truth[1:])]),
                    'truth_physical':physical(name+'_truth',starts,tangents),
                    'midpoint_physical':physical(name+'_midpoint',predstarts,tangents)}
        alltruth.append(truth);results[name]=pi
    # Cross-combine AB input with wrong *quantized* hidden port; check both endpoints.
    swaps=[]
    for i,name in enumerate(data):
        for j in (1,2):
            a,b=results[name][j];l,h=b64(alltruth[1-i][j])
            gap=max(l-b,a-h);assert gap>0
            swaps.append({'observed_AB_from':name,'wrong_port':['AB','BC','CA'][j],
                          'wrong_bin':rational((l,h)),'strict_interval_separation':str(gap)})
    return {'scope':'synthetic fixed-normal three-face loop only; no competition layout input or improvement',
            'pinned_official_v20_sha256':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
            'pandas_version':pd.__version__,'rounding':'floor to 1/64; use conservative closed bounds',
            'positive_signed_inward_normals':spans(common),'normals_only_intervals_for_both':spans(predict(common)),
            'validation_fixtures':data,'crossed_negative_controls':swaps}
print(json.dumps(run(),indent=2))
