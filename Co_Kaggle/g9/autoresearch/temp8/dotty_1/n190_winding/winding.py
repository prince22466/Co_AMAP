"""n190: bounded physical winding-band construction with matched cap screens."""
import argparse, csv, hashlib, io, json, math, subprocess, tempfile
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from autoresearch.common.geometry import save_candidates
from autoresearch.temp8.dotty_1.target318.seam_growth import four_paths
from autoresearch.common.score_official import verify
import pandas as pd
W=(13.999999,13.992)
ARMS=('rounded_square','circular','sharp_square')
SAMPLES=1600
GUARD=3e-8
LIMIT=184
N=190
OPT_ITEM_CREDIT=(math.sqrt(2)-1)/(math.sqrt(2)+1)
def gaps(q,threshold=-GUARD):
    p=q[:,:3]
    near=cKDTree(p[:,:2]).query_pairs(1.414214,output_type='ndarray')
    i,j=near.T
    z=p[j,:2]-p[i,:2];a,b=p[i,2],p[j,2]
    h=.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)))
    def pg(t):
        c,s=np.cos(t),np.sin(t)
        return np.maximum(abs(c*z[:,0]+s*z[:,1]),abs(c*z[:,1]-s*z[:,0]))
    want=(h-np.maximum(pg(a),pg(b))>threshold)&(np.sum(z*z,axis=1)<=2.00000012)
    return near[want]
def screen(q,E,have):
    n=len(q)
    angles=np.abs((q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
    t=np.cos(angles)+np.sin(angles);c=(t-1)/(t+1)
    i,j=E.T
    # Positive weights <0.001 only break cardinality ties. Independent
    # binary graph solve audits complete shortlist, not all registrations.
    G=coo_matrix((np.ones(2*len(E)),(np.repeat(np.arange(len(E)),2),E.ravel())),shape=(len(E),n)).tocsc()
    M=milp(-1.-.001*c,integrality=np.ones(n),bounds=Bounds(0,1.),
           constraints=LinearConstraint(G,-np.inf,1.),options={'time_limit':.25,'mip_rel_gap':0.,'threads':1})
    S=np.asarray(have,dtype=bool)
    if M.x is not None:
        z=np.rint(M.x).astype(bool)
        if np.count_nonzero(z)>np.count_nonzero(S) or (np.count_nonzero(z)==np.count_nonzero(S) and c[z].sum()>c[S].sum()):
            S=z
    assert not (S[i]&S[j]).any()
    assert S.any()
    _,x=connected_components(coo_matrix((np.ones(2*len(E)),(np.r_[i,j],np.r_[j,i])),shape=(n,n)).tocsr(),directed=False)
    return S,dict(n=int(np.count_nonzero(S)),mip_status=int(M.status),
            cardinality_upper=None if not hasattr(M,'mip_dual_bound') or M.mip_dual_bound is None else int(math.floor(-float(M.mip_dual_bound)+1e-6)),
            angular_credit=float(c[S].sum()),above_5deg=int(np.count_nonzero(angles[S]>=np.deg2rad(5))),
            above_20deg=int(np.count_nonzero(angles[S]>=np.deg2rad(20))),graph_edges=len(E),
            largest_conflict_component=int(np.bincount(x).max()),
            per_band={int(b):int(np.count_nonzero(S&(q[:,3]==b)))for b in np.unique(q[:,3])})
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(out,name,Q):
    raw=[tuple(format(v,'.17g') for v in x)for x in Q[:,0:3]]
    p=out/(name+'.csv');save_candidates(p,{len(raw):raw})
    # Audit the real serialized container, including IDs, not an array copy.
    s=p.read_text()
    def rows(t):
        return [tuple(x[k] for k in ('x','y','angle')) for x in csv.DictReader(io.StringIO(t))]
    d={}
    for mode,t in (
         ('decimal',rows(s)),('python_float_repr',[tuple(repr(float(a))for a in x)for x in rows(s)]),
         ('pandas_round_trip',rows(pd.read_csv(io.StringIO(s),float_precision='round_trip').to_csv(index=False))),
         ('pandas_default',rows(pd.read_csv(io.StringIO(s)).to_csv(index=False)))):
        n,score,loc,why=verify((len(raw),t))
        d[mode]=dict(side=loc,score=score,reason=why)
    assert all(t['side'] for t in d.values()),(name,d)
    return dict(n=len(raw),side=max(float(t['side'])for t in d.values()),routes=d,sha256=digest(p),csv=p.name)
def parse(raw,out):
    it=iter(raw.splitlines())
    group=[]
    for h,L in enumerate(W):
        for arm,name in enumerate(ARMS):
            a,b,n,best,maxbank,m,global_bound=map(int,next(it).split());assert (a,b)==(h,arm)
            hist={int(k):int(v)for k,v in (p.split(':')for p in next(it).split())}
            assert sum(hist.values())==n and max(hist)==global_bound
            rec=[];pose=[]
            for _ in range(m):
                ix,num,nhave,c,upper=next(it).split();ix,num,nhave,upper=map(int,(ix,num,nhave,upper))
                p=np.array([list(map(float,next(it).split()))for _ in range(num)])
                S=(p[:,4]==1);assert S.sum()==nhave
                hmax=(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))*.5
                assert (abs(p[:,:2]).max(axis=1)+hmax).max()<L/2
                E=gaps(p);B=gaps(p,GUARD)
                labels=np.asarray(p[:,5],dtype=int)
                assert np.array_equal(np.unique(labels),np.arange(upper))
                edge=set(map(tuple,B))
                for g in range(upper):
                    j=np.flatnonzero(labels==g)
                    assert all((u,v) in edge for off,u in enumerate(j) for v in j[off+1:])
                assert not (S[E[:,0]]&S[E[:,1]]).any()
                match,stats=screen(p,E,S)
                stats.update(bank=num,greedy=nhave,trial=ix,greedy_credit=float(c),
                             constructive_guarded_upper=upper,guarded_cross_edges=int(np.count_nonzero(p[B[:,0],3]!=p[B[:,1],3])),
                             guarded_within_edges=int(np.count_nonzero(p[B[:,0],3]==p[B[:,1],3])),
                             best_possible_credit_after_adding_missing=stats['angular_credit']+max(0,N-stats['n'])*OPT_ITEM_CREDIT,
                             needed_credit=N-L*math.floor(L))
                rec.append(stats);pose.append(p[match])
            ix=max(range(m),key=lambda j:(rec[j]['n'],rec[j]['angular_credit']))
            r=rec[ix]
            assert max(r['constructive_guarded_upper']for r in rec)==global_bound
            cert=save(out,f'{L}_{name}_{r["n"]}',pose[ix])
            assert cert['side']<=L
            go=cert['n']>=LIMIT and r['best_possible_credit_after_adding_missing']>=r['needed_credit']
            group.append(dict(width=L,arm=name,registrations=n,largest_optional_bank=maxbank,global_greedy_max=best,all_bank_guarded_upper=global_bound, guarded_upper_histogram=hist,
                             finalists=rec,selected=ix,offer=cert,advance_material=go))
    assert next(it,None) is None
    return group
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);a.add_argument('--cached-cpp-output',type=Path);z=a.parse_args();D=z.out
    D.mkdir(exist_ok=True,parents=True)
    spec=dict(N=N,widths=W,samples_per_width_arm=SAMPLES,minimum_continue_exact_n=LIMIT,
              angular_credit_needed='best possible missing angles must satisfy derived tilt-credit bound',
              donor_input=False,process_budget=2,continue_if='rounded material gate only')
    (D/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    if z.cached_cpp_output:
        raw=z.cached_cpp_output.read_text()
    else:
        with tempfile.TemporaryDirectory() as b:
            B=Path(b)
            subprocess.run(['g++','-O3','-march=native','-fopenmp',str(Path(__file__).with_suffix('.cpp')),'-o',str(B/'w')],check=True)
            subprocess.run([str(B/'w'),str(B/'raw'),str(SAMPLES)],check=True)
            raw=(B/'raw').read_text()
    groups=parse(raw,D)
    base=np.array([(1.00000012*x,1.00000012*y,0.)for x in range(-6,7)for y in range(-6,7)])
    grid=save(D,'upright_grid_169',base)
    ans=dict(spec=spec,cpp_raw_hash=hashlib.sha256(raw.encode()).hexdigest(),
             groups=groups,upright_sanity_grid=grid)
    (D/'receipt.json').write_text(json.dumps(ans,indent=2)+'\n')
if __name__=='__main__':main()
