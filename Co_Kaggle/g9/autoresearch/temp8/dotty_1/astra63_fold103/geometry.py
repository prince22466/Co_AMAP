"""An 8x8 clipped grain re-registered on two opposed skew edge layers."""
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from ..ultra_58_phasehub.core import audit_control
from ..ultra_318.strike import verts,intra,V20
from autoresearch.common.score_official import metric_v20
from decimal import Decimal as D
W=10.67423204736; g=1.0000001; f=1.e-6
def shape(width,fold):
    Z=np.array([(f+(i+.5)*g,f+(j+.5)*g,0.) for i in range(4) for j in range(4-i)])
    U=np.concatenate([np.c_[width/2+(Z[:,:2]-width/2)*r,Z[:,2]]
            for r in ((1,1),(1,-1),(-1,1),(-1,-1))])
    i,j=np.array([(a,b) for a in range(-7,8,2) for b in
                  (range(-6,7,2) if fold and abs(a)==7 else
                   range(-5,6,2) if abs(a)==7 else range(-7,8,2))]).T
    X=width/2+g*np.c_[i-j,i+j]/(2*np.sqrt(2))
    T=np.c_[X,np.full(len(X),np.pi/4)]
    return np.r_[U,T]

def analytic():
    # 1.414214 upper bound on sqrt(2), all signs below with decimal endpoints.
    assert D('1.414214')**2>2 and D('1.414213')**2<2
    eps=D('.000004')
    out=[]
    for z,bearing in [(D(1),0.),(D('.99930'),.04)]:
        assert z*(1+D(str(bearing))*D('3.141593')/180)<=1
        # A=(W-4+2*eps)/sqrt(2)-z; B=W/sqrt(2)-z
        A=(D(str(W))-4+2*eps)/D('1.414213')-z
        B=D(str(W))/D('1.414213')-z
        gap=14*z-2*A-B
        assert A/4<z and gap>0
        out.append(dict(degrees=bearing,proxy=float(z),row_bound=float(A),
                        wall_bound=float(B),exclusion_margin=float(gap),
                        threshold_lower=float((17*z*D('1.414213')+8-4*eps)/3)))
    return out

def leverage():
    # Only the three nearby incumbent scores, no poses.
    path=Path(__file__).parent.parent / 'ultra_five_slack' / 'baseline_details.csv'
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha=='82b14f99d588757569c19df1f50dab70fbea953817cec546c862c59aeefcaac8'
    with path.open() as F:
        L={int(r['n']):float(r['L']) for r in csv.DictReader(F) if int(r['n']) in (102,103,124)}
    return dict(details_sha=sha,sides=L,if_103_target=float(metric_v20.score_puzzle(103,L[103])-metric_v20.score_puzzle(103,W)),
                first_frame_gap=W+1-L[124])

def radius(P):
    x=np.arange(1025)*(W-1)/1024+.5
    R=np.array(np.meshgrid(x,x)).reshape(2,-1).T
    d,i=cKDTree(P[:,:2]).query(R,workers=1)
    j=d.argmax();r=float(d[j]+np.sqrt(.5)*(W-1)/1024+1e-8)
    q=R[j].copy()
    if q[0]>W/2:q=W-q
    _,indices=cKDTree(P[:,:2]).query(q,9)
    return dict(radius_upper=r,point=q.tolist(),nine_nearest=indices.tolist())

def main(root):
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    rows=[]
    for w,s,tag in [(W,False,'clipped'),(W,True,'fold'),(10.65686,True,'tight')]:
        P=shape(w,s);r=audit_control(root/tag,P,w)
        assert r['n']==(102 if s else 100)
        rows.append(dict(mode=tag,sat=intra(P),limits=[verts(P).min((0,1)).tolist(),verts(P).max((0,1)).tolist()],audit=r))
        print(tag,r['n'],r['side'],intra(P))
    data=dict(v20=V20,target=W,leverage=leverage(),grid_bound=analytic(),radius=radius(shape(W,True)),rows=rows)
    print(data['leverage'],data['grid_bound'],data['radius'])
    (root/'receipt.json').write_text(json.dumps(data,indent=2)+'\n')

if __name__=='__main__':main(Path(sys.argv[1]))
