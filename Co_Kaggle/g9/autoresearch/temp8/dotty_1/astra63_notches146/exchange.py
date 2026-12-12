"""Coupled two-notch role transfer and matched controls, with no free-pose fit."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from ..astra63_slats146.geometry import W,A,V,T,P,R,g,stats,conflicts,intra,audit_control,V20
LT=[24,19,23,29];LV=[31,37,38,43];RT=[25,30,26,20];RV=[61,55,54,49]

FREE=LT+RT+[50+i for i in LV+RV]
FIXED=np.setdiff1d(np.arange(144),FREE)
assert len(FIXED)==128

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def verify_inputs():
    assert sha(Path('autoresearch/common/official_v20.ipynb'))==V20
    root=Path(__file__).resolve().parent.parent/'astra63_slats146'
    hashes={}
    for folder,H,expected in [
        ('join',P,'cf7e44343c506b61f83eec607179ff544b5aff539fd8ed92b30a41774f83f70b'),
        ('rewrite',R,'d02652d386ba785f57825431c38f3411bebbbde1d696ad83d74763eccec39f73')]:
        p=root/folder/'assembly_144_12.57878.csv'
        [(n,rows)]=list(groups(p))
        hashes[folder]=sha(p)
        assert hashes[folder]==expected and n==144 and np.array_equal(H,np.asarray(rows,float))
    return hashes

def plug(t=4.6,shift=.47):
    # Return poses in orientation of upper (left) interface.
    a=np.deg2rad(t)
    c=np.cos(a);s=np.sin(a);q=c+s
    post=A[31].copy();post[1]-=shift
    y=A[37,1]-.5*(1+q)-1e-6
    dx=min(.5*(1+q),(.5*(1+q)-(y-post[1])*s)/c)
    x=post[0]+dx+1.e-6
    return post,np.array([x,y,a])
def trial(arms,t=4.6,shift=.47):
    Z=V.copy()
    Y=T.copy()
    if 'L' in arms:
        Z[31],Y[24]=plug(t,shift);Z[37]=A[37]
    if 'R' in arms:
        z,y=plug(t,shift)
        for q in (z,y): q[:2]=np.array([W,W-g])-q[:2]
        Z[61],Y[25]=z,y;Z[55]=A[55];Z[54]=A[54]
    return np.r_[Y,Z]

def main(out):
    data=dict(v20=V20,width=W,inputs=verify_inputs(),active=FREE,host_count=len(FIXED),
              notch_angle_degrees=4.6,shoulder_offset=.47,physical=[])
    for arms,shift in [('L',.47),('R',.47),('LR',.47)]:
        Q=trial(arms,shift=shift)
        assert np.array_equal(Q[FIXED],P[FIXED])
        moved=np.flatnonzero(np.max(abs(Q-P),axis=1)>1.e-9)
        D=stats(Q);record=audit_control(out/arms,Q,W)
        D.update(arms=arms,changed=moved.tolist(),centers=[Q[i,:2].tolist() for i in moved],audit=record)
        assert D['n']==144 and record['side']<W
        data['physical'].append(D);print(arms,D['n'],D['pair_min'],record['side'])
    F=trial('LR',shift=0.)
    bad=np.argwhere(np.triu(conflicts(F,F),1))
    assert bad.tolist()==[[20,25],[24,29]]
    data['unmoved_shoulder_control']=dict(collision_pairs=bad.tolist(),min_separation=intra(F))
    (out/'physical.json').write_text(json.dumps(data,indent=2)+'\n')

if __name__=='__main__':main(Path(sys.argv[1]))
