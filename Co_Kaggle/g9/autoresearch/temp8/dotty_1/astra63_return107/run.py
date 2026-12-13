"""n107 paid terminal exchange and throat.
No fitter: same four-label face menu on both physical hosts."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=10.8416671928435
L=10.8466671928434997
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
source_csv=next(p for p in (Path('submission_13.csv'),Path('submissions/submission_13.csv')) if p.is_file())
assert all(sha(source_csv if k=='submission_13.csv' else k)==v for k,v in pins.items())
def donor(n):
    assert n in (106,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(source_csv.open()) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(106)
L0=10.822908044132856
assert len(q)==106
assert abs(verts(q).max()-L0)<1e-10
C=10.841661
A=[81,84,85,102,103,104,105]
S=[82,83,86,87,88,89,90,91]
B=[20,77,100,101]
def mirror(B):return np.c_[C-B[:,1],C-B[:,0],-B[:,2]]
base=q.copy()
base[:36,1]+=C-L0
base[36:81,0]+=C-L0
base[A,:2]+=C-L0
H=np.r_[base,np.zeros((1,3))]
H[A+[106]]=mirror(q[S])
straight=np.delete(base,B,0)
paired=np.delete(H,B,0)
assert len(straight)==102 and len(paired)==103
def candidates(X):
    # B-zone vertices: line intersections of supporting facets on two nearby obstacles.
    lo=np.array([5.4,6.35]);hi=np.array([8.41,8.44])
    J=np.where(((X[:,:2]>=lo-1.42)&(X[:,:2]<=hi+1.42)).all(1))[0]
    D=X[J]
    arm=[]
    for a in [0,q[86,2],-q[86,2],q[84,2],-q[84,2],-np.arctan(3/7)]:
        lines=[]
        for x,y,b in D:
            z=.5*(1+abs(np.sin(a-b))+abs(np.cos(a-b)))
            for f in (a,b,a+np.pi/2,b+np.pi/2):
                c,s=np.cos(f),np.sin(f)
                for k in (-1,1):
                    lines.append([c,s,c*x+s*y+k*z])
        d=np.array(lines)
        u,v=np.triu_indices(len(d),1)
        det=d[u,0]*d[v,1]-d[u,1]*d[v,0]
        ok=abs(det)>1e-8
        u,v,det=u[ok],v[ok],det[ok]
        x=(d[u,2]*d[v,1]-d[u,1]*d[v,2])/det
        y=(d[u,0]*d[v,2]-d[u,2]*d[v,0])/det
        Q=np.c_[x,y,np.full_like(x,a)]
        Q=Q[((Q[:,:2]>=lo)&(Q[:,:2]<=hi)).all(1)]
        keep=np.ones(len(Q),bool)
        I=cKDTree(Q[:,:2]).sparse_distance_matrix(cKDTree(D[:,:2]),np.sqrt(2)+1e-8,output_type='coo_matrix')
        keep[I.row[sat_pairs(Q,D,I.row,I.col)<-1e-10]]=False
        arm.extend(Q[keep])
    role=base[B]
    u,v=np.where(np.sum((role[:,None,:2]-X[None,:,:2])**2,axis=2)<2.00001)
    K=np.ones(len(role),bool);K[u[sat_pairs(role,X,u,v)<-1e-10]]=False
    Q=np.array([*role[K],*arm])
    return Q[np.sort(np.unique(np.round(Q,8),axis=0,return_index=True)[1])]
def capacity(U):
 i,j=np.triu_indices(len(U),1)
 g=sat_pairs(U,U,i,j)>=-1e-5
 nxt=[0]*len(U)
 for a,b in zip(i[g].tolist(),j[g].tolist()):nxt[a]|=1<<b
 hist=[0]*8
 def visit(V,dep):
    hist[dep]+=1
    while V:
        bit=V&-V; V-=bit
        k=bit.bit_length()-1
        visit(V&nxt[k],dep+1)
 visit((1<<len(U))-1,0)
 return hist
def z(i):return .5*(1+abs(np.cos(q[i,2]))+abs(np.sin(q[i,2])))
def seats():
    t=base[B].copy()
    t[0,1]=q[20,1]
    t[1,1]=6.5+C-L0
    v=np.array([[H[105,0]-z(90),C-2.5,0],[q[99,0]+z(99),H[106,1]-z(91),0]])
    return t,v

def verify(out,X):
    # Positive margins while preserving side-one squares.
    Z=np.c_[X[:,:2]*(1+3.e-7)+1.e-6,X[:,2]]
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(X,X,i,j)
    p=sat_pairs(Z,Z,i,j);V=verts(Z);wall=np.minimum(V,W-V).min()
    assert raw.min()>-1e-10 and p.min()>2.e-7 and wall>2.e-7
    rec=audit_control(out,Z,W)
    assert rec['n']==len(Z) and len(rec['routes'])==4 and rec['side']<W
    return dict(n=len(Z),upright=int((abs(Z[:,2])<1e-8).sum()),pairs=len(i),
        nominal_min=raw.min(),min_sat=p.min(),min_wall=wall,
        v20=rec,sha256=sha(out/rec['file']))
def aperture():
    # Conditional projection floor. First seat must separate from #99,
    # second seat from the upright square #76; both in the named throat.
    c,s=np.cos(q[99,2]),np.sin(q[99,2])
    dy=6.56-q[99,1]
    assert 0<dy<.317
    assert 7.4>q[99,0] and 6.45>q[99,1]
    result=[]
    for h in (1.,.99):
        assert h==1 or h*(1+np.deg2rad(.5))<1
        sep=.5*(h+c+s)
        oblique=max(c*sep+s*dy,s*sep+c*dy)
        assert oblique<sep and dy<sep
        x=q[99,0]+sep
        xmax=C-1.5-(1+h)/2
        floor=x+h+1.5+(1+h)/2
        assert floor>L
        result.append(dict(axis_proxy=h,fold_deg=0 if h==1 else .5,min_left=x,
            max_right_nominal=xmax,available_pitch=xmax-x,required_pitch=h,
            minimum_width=floor,max_oblique=oblique,required_sep=sep))
    return result
def main(out):
    data=dict(input_pins=pins,reference=L,material=W,nominal=C,source_width=L0,
        zone_A=A,zone_B=B,mirror_from=S,shift=C-L0,baseline=verify(out/'source',q),
        host=verify(out/'open103',paired),aperture=aperture())
    i,j=np.triu_indices(107,1)
    gaps=sat_pairs(H,H,i,j);bad=gaps<-1.e-10
    data['unpaid_conflicts']=np.c_[i[bad],j[bad],gaps[bad]].tolist()
    assert list(zip(i[bad],j[bad]))==[(100,105),(100,106),(101,106)]
    for name,X,R,returned in zip(('straight','paired'),(straight,paired),seats(),(B,[20,101])):
        U=candidates(X)
        hist=capacity(U)
        assert max(k for k,n in enumerate(hist)if n)==len(R)
        dist,idx=cKDTree(U).query(R)
        assert dist.max()<1.e-8
        report=verify(out/name,np.r_[X,R])
        data[name]=dict(zone_A_roles=len(X)-95,survivors=len(U),
            host=len(X),bearings=np.unique(np.round(U[:,2],8),return_counts=True)[1].tolist(),
            candidate_bearings=np.unique(np.round(U[:,2],8)).tolist(),
            compatible_sets_by_size=hist,selected=idx.tolist(),
            returned_labels=returned,seats=R.tolist(),missing_labels=sorted(set(B)-set(returned)),
            physical=report)
        print(name,len(X),hist,report['n'],report['min_sat'],report['min_wall'],report['v20']['side'])
    path=out/'receipt.json'
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(sha(path),'CPU',process_time()-tick)
if __name__=='__main__':main(Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent)

