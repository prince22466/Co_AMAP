import numpy as np,itertools,json,sys,hashlib
from pathlib import Path
from ..ultra_58_phasehub.core import audit_control
from ..ultra_318.strike import V20
from ..ultra_318.strike import verts,intra,joins
W=12.57878219015
g=1.+1.e-7
f=1.e-6
D=(W-12*g-2*f)
K=np.array(list(itertools.product(range(12),range(12),range(2),range(2))))
U=np.c_[f+(K[:,:2]+.5)*g+K[:,2:]*D,np.zeros(len(K))]
def grid(I,J,offset=(0.,0.),angle=45,shape=(5,5)):
 a=np.deg2rad(angle)
 R=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
 t=np.array(list(itertools.product(*[np.arange(r)-.5*(r-1) for r in shape])))
 z=np.array([I,J])*g+f+D/2+offset
 return np.c_[z+t@gR(a),np.full(len(t),a)]
def gR(a):
 return g*np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
def conflicts(A,B):
 a=A[:,2,None];b=B[None,:,2];u=A[:,0,None]-B[None,:,0];v=A[:,1,None]-B[None,:,1]
 m=.50000002+.5*(abs(np.cos(a-b))+abs(np.sin(a-b)))
 return np.maximum.reduce([abs(np.cos(t)*u+np.sin(t)*v) for t in (a,b,a+np.pi/2,b+np.pi/2)])<m
def filterbank(T):
 a=~conflicts(U,T).any(1)
 return a.reshape(12,12,4)
# Two independently phased lobes. Tune only the join support, not any free pose.
off=(5*np.sqrt(2)-7)/4*g+.00000025
T=np.r_[grid(4,4,(-off,-off)),grid(8,7,(off,off))]
# Literal witness indices: i*48+j*4+px*2+py in the four wall-phase array.
I0=[0,4,8,12,17,21,25,29,33,37,41,45,48,52,56,69,73,77,81,85,89,93,96,100,121,125,129,133,137,141,144,173,177,181,185,189,194,224,229,233,237,242,246,273,277,281,285,290,294,298,325,329,333,338,343,347,377,381,386,390,394,398,427,429,434,438,442,446,450,471,475,477,482,486,490,494,498,502,515,519,523,525,530,534,538,542,546,550,554,559,563,567,571,575]
V=U[I0]
P=np.r_[T,V]
k=K[I0]
k=np.r_[k,[[4,7,0,1],[7,3,1,0]]]
k[(k[:,0]==4)&(k[:,1]>7),3]=1
k[(k[:,0]==7)&(k[:,1]<3),3]=0
A=U[k@np.array([48,4,2,1])]

# Force the two notch-axis seats. Release precisely the colliding cross-interface tips.
selected=np.arange(50)//2!=12
R=np.r_[T[selected],A]

def stats(Q):
    B=verts(Q)
    i,j=np.triu_indices(len(Q),1)
    u=Q[j,:2]-Q[i,:2]
    a=Q[i,2]; b=Q[j,2]
    xy=np.stack([a,a+np.pi/2,b,b+np.pi/2],axis=1)
    gap=np.max(abs(u[:,0,None]*np.cos(xy)+u[:,1,None]*np.sin(xy)),axis=1)-.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)))
    assert B.min()>0 and B.max()<W and np.min(gap)>2.e-8
    return dict(n=len(Q),tilted=int(sum(abs(Q[:,2])>.01)),pairs=len(i),
                pair_min=float(np.min(gap)),bounds=[B.min((0,1)).tolist(),B.max((0,1)).tolist()])

def main(out):
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    mask=filterbank(T);blocked=np.argwhere(filterbank(T[:25]).any(2)&filterbank(T[25:]).any(2)&~mask.any(2))
    assert blocked.tolist()==[[4,7],[7,3]]
    assert np.argwhere(conflicts(A,T)).tolist()==[[94,24],[95,25]]
    # Each nominal upright slot's four modes are mutually exclusive.
    assert int(mask.any(2).sum())==94
    report=dict(v20=V20,target=W,new_needed=146,offset=off,phase_threshold=5*np.sqrt(2)+5.5,
                retention=dict(upright=96,tilted_needed=50,tilted_now=48),
                missing_seats=blocked.tolist(),counterfactual_collisions=np.argwhere(conflicts(A,T)).tolist())
    for name,Q in [('join',P),('rewrite',R)]:
        row=stats(Q);row['audit']=audit_control(out/name,Q,W)
        assert row['n']==144 and row['audit']['side']<W
        report[name]=row
        print(name,row['n'],row['tilted'],row['pair_min'],row['audit']['side'])
    (out/'geometry.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main(Path(sys.argv[1]))
