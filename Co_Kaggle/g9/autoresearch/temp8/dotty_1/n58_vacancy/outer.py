"""Continuous all-bearing reentry upper for three recorded fixed hosts."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from autoresearch.temp8.dotty_1.n58_chord_disjunction.cuts import SEEDS,inp
from autoresearch.temp8.dotty_1.n58_vacancy.vacancy import host,W
from autoresearch.temp8.dotty_1.n115_vortex.vortex import clique_partition
M=192
ANGLES=36
GUARD=3e-8
SELECT=((0,8,'run'),(0,5,'minimal_release'),(1,3,'minimal_release'))
def bound(P, cells=None, half=None, angles=ANGLES):
    h=W/2-.5
    delta=h/M if half is None else half
    rho=math.sqrt(2)*delta
    dtheta=math.pi/(4*angles)
    shrink=(1.-2*rho)/(math.cos(dtheta)+math.sin(dtheta))-2e-8
    centers=np.linspace(-h+delta,h-delta,M)
    X,Y=np.meshgrid(centers,centers)
    XY=np.c_[X.ravel(),Y.ravel()] if cells is None else np.asarray(cells,dtype=float).reshape((-1,2))
    use=np.ones(len(XY),dtype=bool)
    c=np.cos(P[:,2]);s=np.sin(P[:,2])
    for i in range(0,len(XY),2048):
        D=XY[i:i+2048,None,:]-P[None,:,:2]
        p=np.maximum(abs(D[:,:,0]*c+D[:,:,1]*s)-.5,0.)
        q=np.maximum(abs(D[:,:,1]*c-D[:,:,0]*s)-.5,0.)
        use[i:i+2048]=np.all(p*p+q*q>=(.5-rho-GUARD)**2,axis=1)
    left=XY[use]
    D=left[:,None,:]-P[None,:,:2]
    host_proj=np.maximum(abs(D[:,:,0]*c+D[:,:,1]*s),abs(D[:,:,1]*c-D[:,:,0]*s))
    keep=np.zeros(len(left),dtype=bool)
    for t in np.linspace(-np.pi/4,np.pi/4,angles,endpoint=False):
        a,b=math.cos(t),math.sin(t)
        proj=np.maximum(abs(D[:,:,0]*a+D[:,:,1]*b),abs(D[:,:,1]*a-D[:,:,0]*b))
        p=(abs(np.cos(P[:,2]-t))+abs(np.sin(P[:,2]-t)))
        legal=np.all(np.maximum(host_proj-.5*(1+shrink*p),proj-.5*(shrink+p))>=-GUARD,axis=1)
        wall=np.max(abs(left),axis=1)+.5*shrink*(abs(a)+abs(b))<=W/2+GUARD
        keep |= legal&wall
    Q=left[keep]
    rng=np.random.default_rng(515515)
    if len(Q):
        AB=cKDTree(Q).query_pairs(1.,output_type='ndarray')
        i,j=AB.T
        B=AB[np.linalg.norm(abs(Q[i]-Q[j])+2*delta,axis=1)<1.-GUARD]
        degrees=np.bincount(B.ravel(),minlength=len(Q))
        L,ncover=None,len(Q)+1
        for k in range(6):
            order=np.argsort(-degrees+(rng.uniform(0.,3.,len(Q))if k else 0.),kind='stable')
            z,n=clique_partition(len(Q),B,order)
            if n<ncover:L,ncover=z,n
        for k in range(ncover):
            group=Q[L==k]
            assert np.max(np.linalg.norm(abs(group[:,None,:]-group[None,:,:])+2*delta,axis=2))<1.-GUARD
    else:
        L=np.empty(0,dtype=int);ncover=0
    return dict(cells_checked=len(XY),survive_disk_prefilter=len(left),surviving_center_cells=len(Q),centre_half_extent=delta,proxy_side=shrink,
         angle_radius=dtheta,entry_upper=ncover,physical_count_upper=len(P)+ncover,
         cover=[[float(q[0]),float(q[1]),int(l)]for q,l in zip(Q,L,strict=True)])
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('seed_root',type=Path);a.add_argument('archive',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    records=[]
    for i,k,d in SELECT:
        source=z.archive/d/'receipt.json'
        old=json.loads(source.read_text())
        r=next(r for r in old['runs']if r['seed']==i and r['removed_count']==k)
        A=next(a for a in r['arms']if a['arm']=='double_chord_cut')
        _,p,_=inp(z.seed_root/SEEDS[i])
        Q,H=host(p[np.setdiff1d(np.arange(len(p)),A['removed'])])
        assert Q is not None
        validate=hashlib.sha256(np.asarray(Q,dtype='<f8').tobytes()).hexdigest()
        cert=bound(Q)
        cert.update(seed=i,removed=k,source_archive_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),fixed_host_sha256=validate,
            finite_found_full_count=A['material_count'])
        records.append(cert)
    (D/'receipt.json').write_text(json.dumps(dict(width=W,grid=M,angles=ANGLES,
      model='fixed retained hosts; continuous center and bearing reentry via guarded, inscribed square proxy and centre-cell disk clique cover',
      records=records),indent=2)+'\n')
    print([(a['seed'],a['removed'],a['surviving_center_cells'],a['entry_upper'],a['physical_count_upper'])for a in records])
if __name__=='__main__':main()
