"""Reproduce the two-owned-donor connected-retile capacity screen."""
import argparse, csv, hashlib, json, math, os, subprocess, tempfile
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching, connected_components
from autoresearch.common.geometry import bounds, save_candidates
from autoresearch.temp8.dotty_1.target318.seam_growth import four_paths
EPS=3e-8
ASH=np.array([[0,0],[-.015,0],[.015,0],[0,-.015],[0,.015]])
DIAG=np.array([[1,0],[0,1],[1,1],[1,-1],[-1,0],[0,-1],[-1,-1],[-1,1]])
S13="ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def donors(path):
    out={}
    with path.open(newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            n=int(r['n'])
            if n>308:break
            if n<307:continue
            u=out.setdefault(n,[])
            assert int(r['square_id'])==len(u)
            u.append([r[k]for k in ('x','y','angle')])
            if n==308 and len(u)==n:break
    assert {n:len(r)for n,r in out.items()}=={307:307,308:308}
    return out
def centered(raw):
    q=np.array(raw,dtype=float);l,b,r,t=bounds(q);q[:,:2]-=[(l+r)/2,(b+t)/2];return q
def shape(o,H,v):
    a,b,h,mir,rot,mode,th,x,y=v
    A=o[a].copy();A[:,:2]+=ASH[h]
    B=o[b].copy()
    if mir:B[:,1:]*=-1
    for _ in range(rot):
        B[:,:2]=B[:,[1,0]];B[:,0]*=-1
    c,s=math.cos(th),math.sin(th)
    B[:,:2]= B[:,:2]@np.array([[c,s],[-s,c]])+[x,y]
    B[:,2]+=rot*(math.pi/2)+th
    avail=lambda p: np.flatnonzero(abs(p[:,:2]).max(axis=1)+.5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))<H+EPS)
    i,j=avail(A),avail(B);return A[i],B[j],i,j
def graph(A,B):
    axes=lambda a: np.array([np.cos(a),np.sin(a)]).T
    U,V=axes(A[:,2]),axes(B[:,2]);Ur,Vr=U[:,[1,0]]*[-1,1],V[:,[1,0]]*[-1,1]
    d=A[:,None,:2]-B[None,:,:2]
    h=.5*(1+abs(U@V.T)+abs(Ur@V.T))-EPS
    q=lambda u,r,d: np.maximum(abs(np.einsum('ijk,ik->ij',d,u)),abs(np.einsum('ijk,ik->ij',d,r)))
    r0=(d*d).sum(axis=2)
    return ((q(U,Ur,d)<h)&(q(V,Vr,d.swapaxes(0,1)).T<h)&(r0<=1.999999999999))|(r0<.99999988)
def components(g):
    if not len(g):return []
    d=g[:,None,:2]-g[None,:,:2]
    k,l=connected_components(csr_matrix((d*d).sum(axis=2)<=1.58**2),directed=False)
    return sorted(map(int,np.bincount(l)),reverse=True)
def exact(q):
    for eps in (0.,5e-8,1.5e-7,4.5e-7,2e-6):
        s=q.copy();s[:,:2]*=1+eps
        r=[[format(a,'.17g') for a in v]for v in s]
        verdict=four_paths(r)
        if all(z['side'] is not None for z in verdict.values()):
            return r,eps,verdict
    return None,None,verdict
def parse_result(raw,source,out):
    it=iter(raw.splitlines())
    records=[]
    for Lexp in (17.9844,17.999999):
        tag,L=next(it).split();L=float(L);assert tag=='WIDTH' and L==Lexp
        for arm in ('cross','self'):
            tested,cut_checked=map(int,next(it).split())
            hist={int(k):int(v)for k,v in (p.split(':')for p in next(it).split())}
            assert sum(hist.values())==tested
            for variant in ('open_capacity','macro_cut'):
                w=next(it).split();N,nb,di,nn=map(int,w[:4]);reg=tuple(map(int,w[4:10]))+tuple(map(float,w[10:]))
                na,nb,M=map(int,next(it).split())
                A,B,ia,ib=shape(source,L/2,reg)
                assert [na,nb]==[len(A),len(B)]
                G=graph(A,B);mm=np.count_nonzero(maximum_bipartite_matching(csr_matrix(G))>=0)
                assert M==mm
                loaded=[]
                for l in it:
                    if l=='END':break
                    g,i,x,y,a=l.split();loaded.append((int(g),int(i),float(x),float(y),float(a)))
                assert len(loaded)==N
                bank=np.array([p[0]for p in loaded]);ids=np.array([p[1]for p in loaded])
                a=np.searchsorted(ia,ids[bank==0]);b=np.searchsorted(ib,ids[bank==1])
                assert np.array_equal(ia[a],ids[bank==0]) and np.array_equal(ib[b],ids[bank==1])
                assert not G[a[:,None],b].any()
                cut_bound=None
                if variant=='open_capacity':
                    assert N==len(A)+len(B)-M==max(hist)
                else:
                    cnt=[]
                    for d in DIAG:
                        order=np.argsort(B[:,:2]@d,kind='stable')
                        gone=np.maximum.accumulate(G[:,order],axis=1).sum(axis=0)
                        IX=np.where((np.arange(len(order))+1>=40)&(gone>=40)&(len(A)-gone>=55))[0]
                        cnt.extend(list(len(A)-gone[IX]+IX+1))
                    cut_bound=int(max(cnt));assert cut_bound==N
                data=np.asarray([p[2:]for p in loaded])
                assert np.max(abs(data[bank==0]-A[a]),initial=0.)<5e-15
                assert np.max(abs(data[bank==1]-B[b]),initial=0.)<1.6e-14
                rows,margin,v=exact(data)
                size=None if rows is None else max(float(r['side'])for r in v.values())
                key=f'{L:.6f}_{arm}_{variant}'
                path=out/f'{key}_{N}.csv'
                if rows is not None:
                    save_candidates(path,{N:rows})
                records.append(dict(window=L,arm=arm,method=variant,registrations=tested,
                    registrations_cut_examined=cut_checked,histogram=hist if variant=='open_capacity' else None,
                    count=N,cross_matching_size=M,matching_vertex_bound=len(A)+len(B)-M,
                    matched_host_active=len(A),matched_graft_active=len(B),fold_registration=reg,
                    cut_direction=di,cut_length=nn,cut_scan_independent_best=cut_bound,
                    exact_side_max=size,center_expansion=margin,routes=v,csv=path.name if rows else None,
                    csv_sha256=sha(path) if rows else None,
                    host_component_sizes_1p58=components(data[bank==0]),
                    graft_component_sizes_1p58=components(data[bank==1]),
                    n_host=int((bank==0).sum()),n_graft=int((bank==1).sum())))
    assert next(it,None) is None
    return records
def planted():
    # Two distinct incomplete whole-unit grids whose voids are complementary.
    # An eight-column full sector closes the deficit only by evicting 92 hosts.
    grid=np.array([(1.0000002*(x-7.5),1.0000002*(y-7.5),0.) for x in range(16)for y in range(16)])
    x=np.repeat(np.arange(16),16);y=np.tile(np.arange(16),16)
    A=grid[(x<10)|(y>=6)]
    B=grid[((x<4)&(y>=6))|(x>=8)]
    G=graph(A,B)
    M=np.count_nonzero(maximum_bipartite_matching(csr_matrix(G))>=0)
    right=B[:,0]>=0.
    lost=G[:,right].any(axis=1)
    Q=np.r_[A[~lost],B[right]]
    assert len(A)==220 and len(B)==168 and right.sum()==128 and lost.sum()==92
    assert len(Q)==len(A)+len(B)-M==256
    r,e,v=exact(Q)
    assert r is not None
    return dict(a=len(A),b=len(B),matching=int(M),grafted=int(right.sum()),removed=int(lost.sum()),union=len(Q),routes=v)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--cached-cpp-output',type=Path,help='Resume from completed C++ scan (without claiming a clean replay)')
    q=p.parse_args()
    q.out.mkdir(exist_ok=True,parents=True)
    source=donors(q.baseline)
    srcinfo={n:four_paths(r)for n,r in source.items()}
    center=[centered(source[n]) for n in (307,308)]
    assert sha(q.baseline)==S13
    spec=dict(donors=(307,308),target=318,strict=18.,stretch=17.9844,
              preregister='All configurations first evaluated via a relaxed independent-set bound; no fitter unless >=318 in that superset and a credible macroscopic cut.',
              arms=('cross-donor','same-donor control'),cpu_limit=2,only_owned_source=True)
    (q.out/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    if q.cached_cpp_output:
        raw=q.cached_cpp_output.read_text()
    else:
        with tempfile.TemporaryDirectory() as d:
            h=Path(d)
            cpp=Path(__file__).with_suffix('.cpp')
            subprocess.run(['g++','-O3','-march=native','-fopenmp',str(cpp),'-o',str(h/'retile')],check=True)
            data=''.join(str(len(a))+'\n'+''.join(' '.join(str(v)for v in row)+'\n'for row in a)for a in center)
            (h/'donors').write_text(data)
            subprocess.run([str(h/'retile'),str(h/'donors'),str(h/'out')],check=True)
            raw=(h/'out').read_text()
    d=dict(spec=spec,baseline_sha256=S13,donor_v20=srcinfo,guard=EPS,
           cpp_output_sha256=hashlib.sha256(raw.encode()).hexdigest(),planted=planted(),runs=parse_result(raw,center,q.out))
    (q.out/'receipt.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
