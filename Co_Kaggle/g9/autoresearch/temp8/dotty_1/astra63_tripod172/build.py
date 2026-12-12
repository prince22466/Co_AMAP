"""An anti-diagonal pair of rational sheared wings and a central angular island."""
import json,sys,hashlib
from pathlib import Path
from ..ultra_58_phasehub.core import audit_control
from ..ultra_318.strike import V20
import numpy as np,itertools
from ..ultra_318.strike import verts,intra,joins
W=13.60968985328
g=1.+1.e-7
f=1.e-6
D=(W-13*g-2*f)
K=np.array(list(itertools.product(range(13),range(13),range(2),range(2))))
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
 return a.reshape(13,13,4)
def arm(phase):
    shape=list(itertools.product(range(3),range(5)))+[(3,2)]
    ux,uy=np.array([.8,.6]),np.array([-.6,.8]); theta=np.arctan(.75)
    t=np.array([g*(i*ux+j*uy) for i,j in shape])
    t+=.85-t.min(0)
    t+=[phase[j]*ux+phase[5+i]*uy for i,j in shape]
    return np.c_[t,np.full(len(t),theta)]
QX=[.44356262,.44356262,.19000157,.01108396,-.30610525,-.19581167,-.19581167,-.19581167,-.02999976]
T=arm(QX);F=np.r_[T,np.c_[W-T[:,[1,0]],-T[:,2]]]
modes={
 'trio':'000.111111111/00...11111111/0....1.111111/.....0..11111/2........1111/2.3.......111/2022.......11/20222....3111/222222......1/2222222....../22222220....3/2222223....33/222222222.333',
 'center':'0000000000001/0000000001111/0000000111111/000000..11111/00000....1111/0000......111/0002......311/02022....3331/020222..33331/0202222333331/0202222222231/0222222222221/2222222222223',
 'wings':'000.111111111/00...31111111/0....31111111/.....21111111/2....31111111/2.33331111111/2233331113111/2333331113111/22222220....1/22222220...../22222220....3/2223333....33/222222222.333'}
Y=grid(6,7)
G={'trio':np.r_[Y,F],'center':Y,'wings':F}
def assemble(tag):
    S=modes[tag].replace('/','')
    assert len(S)==169
    idx=[4*i+int(c) for i,c in enumerate(S) if c!='.']
    return np.r_[G[tag],U[idx]]

# Outward guard: place the diagonal central square centers on a 1e-8 grid,
# keep the inscribed projection thresholds .70710 and 1.70710.
def central_guard():
    S=10**8
    Z=np.rint(Y[:,:2]*S).astype(np.int64)
    D0=Z[None,:,:]-np.rint(U[:,:2]*S).astype(np.int64)[:,None,:]
    d=abs(D0)
    ok=~((np.max(d,axis=2)<120710000)&(np.sum(d,axis=2)<170710000)).any(1)
    assert np.array_equal(ok,filterbank(Y).ravel())
    return ok

def phase_bound():
    # Coordinates of upright mode centers and rational wing base points.
    S=10**11;R=48*S//100
    a=central_guard()
    mask=a&(K[:,:2]<6).all(1)
    active=K[mask,0]*6+K[mask,1]
    N=np.array([[4,3],[-3,4],[5,0],[0,5]],dtype=np.int64)
    G=S+S//10**7;pad=S//10**6
    delta=1360968985328-13*G-2*pad
    assert (2*pad+13*G+delta)==int(round(W*S))
    V=pad+(K[mask,:2]*2+1)*(G//2)+K[mask,2:]*delta
    I,J=np.array(list(itertools.product(range(3),range(5)))+[(3,2)]).T
    X=85*S//100 + np.c_[4*I+3*(4-J),3*I+4*J]*(G//5)
    F0=np.array([5,0,4,3]);F1=np.array([0,5,-3,4])
    D0=2*(V@N.T)[:,None,:]
    def cost(L,H):
        # Projection centers and radii scaled by 2*5*S.
        M=L+H;D=H-L
        A=2*(X@N.T)+M[J,None]*F0+M[5+I,None]*F1
        radius=D[J,None]*abs(F0)+D[5+I,None]*abs(F1)
        if np.any(A[:,2:]+radius[:,2:]<7*S):return -1
        blocked=np.all(abs(D0-A)+radius<12*S,axis=2).any(1)
        return int(np.unique(active[~blocked]).size)
    def prop(L,H):
        L[:5]=np.maximum.accumulate(L[4::-1])[::-1]
        H[:5]=np.minimum.accumulate(H[:5])
        L[5:]=np.maximum.accumulate(L[5:])
        H[5:]=np.minimum.accumulate(H[:4:-1])[::-1]
        return L,H
    stack=[(np.full(9,-R),np.full(9,R))]
    stats={};nodes=0
    while stack:
        l,u=stack.pop();nodes+=1
        assert nodes<50000 and np.all(l<=u)
        cap=cost(l,u)
        if cap<=14:
            stats[cap]=stats.get(cap,0)+1;continue
        j=int(np.argmax(u-l));assert u[j]-l[j]>=2
        v=(l[j]+u[j])//2
        x,y=l.copy(),u.copy();x[j]=y[j]=v
        stack.extend((prop(x,u),prop(l,y)))
    m=a.reshape(13,13,4).any(2)
    outside=int(m.sum()-m[:6,:6].sum()-m[7:,7:].sum())
    assert outside==79
    return dict(nodes=nodes,leaves=stats,flank=max(stats),outside=outside,
                total_upper=57+2*max(stats)+outside)


def main(root):
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    b=phase_bound()
    assert b['total_upper']==164
    report=dict(v20=V20,target=W,material=dict(tilted=57,upright_required=115),register=QX,
                conditional=b,runs={})
    for tag in modes:
        P=assemble(tag);Q=G[tag]
        A=filterbank(Q);available=int(A.any(2).sum())
        pairs=[]
        if tag=='trio':
            for a,c in [((2,5),(2,6)),((7,10),(6,10))]:
                phases=np.arange(len(U)).reshape(13,13,4)
                I=phases[a][A[a]];J=phases[c][A[c]]
                assert len(I) and len(J) and conflicts(U[I],U[J]).all()
                pairs.append(dict(a=a,b=c,ia=I.tolist(),ib=J.tolist()))
        assert len(P)==len(Q)+available-len(pairs)
        V=verts(P);w=audit_control(root/tag,P,W)
        report['runs'][tag]=dict(tilted=len(Q),individual=available,forced_pairs=pairs,
                                  all_pairs=len(P)*(len(P)-1)//2,compatible_uprights=len(P)-len(Q),
                                  sat=intra(P),low=V.min((0,1)).tolist(),high=V.max((0,1)).tolist(),audit=w)
        print(tag,w['n'],w['side'],available,len(P)-len(Q),intra(P))
    print(b)
    (root/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main(Path(sys.argv[1]))
