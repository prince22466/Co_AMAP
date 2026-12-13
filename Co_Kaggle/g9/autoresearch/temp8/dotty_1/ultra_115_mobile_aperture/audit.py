"""Audit guarded common polygons, saved cover partitions, physical control."""
import argparse,hashlib,io,itertools,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from .mobile import (
    BASE,V20,common_polygon,donor_domains,centered,donors)
from ..ultra_318.strike import verts
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify

T=np.longdouble
def support(t):return np.abs(np.cos(t))+np.abs(np.sin(t))

def arc_support(poly,a,half,R):
    # For every extreme of the move box and the affine polygon, maximize
    # a linear projection on every continuous normal arc independently.
    A=np.asarray(poly,dtype=T)
    C=T(1)*np.array(list(itertools.product((-1,1),repeat=2)),dtype=T)*np.asarray(R,dtype=T)
    vv=(A[:,None,:]+C[None,:,:]).reshape(-1,2)
    u=vv[:,0];v=vv[:,1];best=-np.inf
    beta=np.arctan2(v,u)
    PI=T('3.141592653589793238462643383279502884')
    for k in range(4):
        mid=T(a)+k*PI/2
        l=mid-T(half);h=mid+T(half)
        mx=np.maximum(np.cos(l)*u+np.sin(l)*v,np.cos(h)*u+np.sin(h)*v)
        stationary=np.ceil((l-beta)/(2*PI))<=np.floor((h-beta)/(2*PI))
        mx=np.where(stationary,np.sqrt(u*u+v*v),mx)
        best=max(best,float(mx.max()))
    return best

def cover_slack(boxes,cover,nb):
    X=np.asarray(boxes,dtype=T).reshape(-1,5)
    assert sorted(i for row in cover for i in row)==list(range(len(X)))
    pairs=[(i,j) for row in cover for i,j in itertools.combinations(row,2)]
    if not pairs:return None
    I,J=np.asarray(pairs,int).T
    X0=X[I];Y0=X[J]
    d0=X0[:,1:3]-Y0[:,3:5];d1=X0[:,3:5]-Y0[:,1:3]
    V=np.maximum(abs(d0),abs(d1))
    s0=1-np.sqrt((V*V).sum(axis=1))
    sig=np.array(list(itertools.product((0,1),repeat=2)))
    D=d0[:,None,:]+(d1-d0)[:,None,:]*sig[None,:,:]
    PI=T('3.141592653589793238462643383279502884')
    a=PI/2*(X0[:,0]+T('.5'))/nb
    b=PI/2*(Y0[:,0]+T('.5'))/nb
    H=T('.5')/support(PI/(4*nb))
    sl=[]
    for axis in (a,a+PI/2,b,b+PI/2):
        N=np.stack((np.cos(axis),np.sin(axis)),axis=1)
        m=np.abs(np.sum(D*N[:,None,:],axis=2)).max(axis=1)
        sl.append(H*(support(axis-a)+support(axis-b))-m)
    sg=np.maximum(s0,np.min(sl,axis=0))
    assert min(sg)>4e-6
    return float(min(sg))

def parsers(path):
    [(n,d)]=list(groups(path));D={'decimal':d,'python':[[repr(float(x)) for x in r] for r in d]}
    for k,m in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        t=pd.read_csv(path,float_precision=m).to_csv(index=False)
        D[k]=list(map(tuple,pd.read_csv(io.StringIO(t),dtype=str)[['x','y','angle']].to_numpy()))
    out={}
    for k,r in D.items():
        z=verify((n,r));V=verts(np.asarray(r,float))
        assert z[2] is not None and V.min()>=0 and V.max()<=2+np.sqrt(.5)+1.6e-6
        out[k]=dict(v20=z,wall_min=float(V.min()),wall_max=float(V.max()))
    return out

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('run',type=Path);args=a.parse_args();p=args.run
    b=Path('submission_13.csv');assert hashlib.sha256(b.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    D=donors(b);R=json.loads((p/'report.json').read_text())
    W=parsers(p/R['control']['witness']['file'])
    a0=[];current=[]
    for r in R['records']:
        v=cover_slack(r['options'],r['cover'],r['bins'])
        if v is not None:current.append(v)
        if not r['polygon']:continue
        n=r['donor'];L=r['width'];tau=np.deg2rad(r['rotation'])
        Q=centered(D[n],L)
        (Lo,Hi),J=donor_domains(Q,L,r['move'],tau)
        assert J==r['donor_domains']
        rr=(Hi-Lo)/2
        for theta,R0 in zip(Q[:,2],rr):
            h=arc_support(common_polygon(theta,tau,R0),theta,tau,R0)
            a0.append(.5-h)
        for q in range(r['bins']):
            half=np.pi/(4*r['bins']);theta=(2*q+1)*half
            h=arc_support(common_polygon(theta,half,np.zeros(2),steps=2),theta,half,np.zeros(2))
            a0.append(.5-h)
    assert min(a0)>5e-7
    z=dict(records=len(R['records']),arcs_tested=len(a0),arc_support_guard=min(a0),
           minimum_pair_cover_guard=min(current),control=W)
    o=p/'outliers.json'
    if o.exists():
        O=json.loads(o.read_text());extra=[]
        for r in O:
            bins=r['bins'];n=r['donor'];boxes=r['full_boxes']
            cover_slack(boxes,r['full_cover'],bins)
            assert max(row['cap'] for row in r['records'])==r['max_cap']
            for row in r['records']:
                assert row['cap']==n-1+len(row['cover'])
                v=cover_slack(boxes+row['extra_boxes'],row['cover'],bins)
                if v is not None:extra.append(v)
        z['outlier_cover_count']=sum(len(r['records']) for r in O)
        z['outlier_minimum_pair_cover_guard']=min(extra)
    (p/'audit.json').write_text(json.dumps(z,indent=2)+'\n')
    print(json.dumps(z,indent=2))

if __name__=='__main__':main()
