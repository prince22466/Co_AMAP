"""171 to 170: rational register defect in two-stage lobes. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=13.53053390593275
L=13.571428571428584
def sha(path):return hashlib.sha256((Path("submissions")/path if path=="submission_13.csv" else Path(path)).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
def donor(n):
    assert n in (171,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(open('submissions/submission_13.csv')) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(171)
C=13.530527
g=np.arange(36)
A=g[(abs(q[g,2])<1e-8)]
B=g[(abs(q[g,2])>.01)]
R=np.array([[.8,-.6],[.6,.8]])
TL=q[:36].copy()
TL[:,1]-=6
S=C-8;T=C-6
D=R
UV=TL[B,:2]@R
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))
def base(S):
    X=TL.copy()
    X[[0,1,2,3,4,5,6,7,8,9],0]+=S-(L-8)
    X[[3,4,5,6,7,8,9,20,21,22],1]+=S-(L-8)
    return X
G=base(S)
# Exact max-equality arrangement calculation. Coordinates multiplied by K.
# Only rational directions (x,y), tilted frame U,V, and hinge frame.
K=156_000_000
U=(4,3);V=(-3,4);X=(1,0);Y=(0,1)

def anchors(s,mode):
    s*=K//10**6
    half=K//2
    P=[(s-half-i*K,s+2*K-half-j*K,False)
       for i,j in [(0,0),(1,0),(2,0),(0,1),(1,1),(0,2),(0,3)]]
    P+=[(half+i*K,s+2*K-half-j*K,False)for i,j in [(0,0),(1,0),(0,1)]]
    P+=[(half+i*K,half+j*K,False)for i,j in [(0,0),(1,0),(2,0),(0,1),(1,1),(0,2),(0,3)]]
    if mode<8:
        P+=[(s-half-i*K,half+j*K,False)for n,(i,j)in enumerate([(0,0),(1,0),(0,1)])if mode&(1<<n)]
    else:
        d=K*17//26
        e=(s-5*K-5*K//13)*5
        assert e%12==0
        P+=[(s-d+e//12,d,True)]
        if mode&1:P+=[(7*half,half,False)]
        if mode&2:P+=[(s-half,half+2*d,False)]
    return P
def obstructions(mode,mins):
    P,Q=(anchors(s,mode) for s in mins)
    groups=[]
    for (x,y,p),(z,w,q) in zip(P,Q):
        assert p==q
        dirs=[(*U,5),(*V,5)]+([(12,5,13),(-5,12,13)] if p else [(1,0,1),(0,1,1)])
        h=72*K//65 if p else 6*K//5
        groups.append([(r*a,r*b,d*h+min(r*(a*x+b*y),r*(a*z+b*w)))for a,b,d in dirs for r in (-1,1)])
    return np.array(groups,np.int64)
def window(n,L,H):
    a,b=n
    return [(a,b,L),(-a,-b,-H)]
def ub(mode,slits,mins):
    # Every feasible component of each bounded SAT branch has an extreme point
    # at an intersection of two boundary lines (true for points/segments too).
    obs=obstructions(mode,mins)
    h=7*K//10
    s=mins[1]*(K//10**6)
    walls=np.array(window(X,h,s-h)+window(Y,h,s+2*K-h),np.int64)
    lin=np.unique(np.vstack([walls,obs.reshape(-1,3),[p for s in slits for p in s]]),axis=0)
    assert np.abs(lin[:,:2]).max()<=12 and np.abs(lin[:,2]).max()<200*K
    a,b,c=lin.T
    i,j=np.triu_indices(len(a),1)
    d=a[i]*b[j]-b[i]*a[j];keep=d!=0
    i=i[keep];j=j[keep];d=d[keep]
    x=(c[i]*b[j]-b[i]*c[j])*np.sign(d)
    y=(a[i]*c[j]-c[i]*a[j])*np.sign(d)
    p=np.stack([x,y,-abs(d)],1)
    p=p[(p@walls.T>=0).all(1)]
    for g0 in obs:
        p=p[(p@g0.T>=0).any(1)]
    # Report conservative outward floor/ceil to 1e-6
    def get(B,n):
        if not len(B):return None
        a=B[:,:2]@np.array(n,np.int64)
        d=-B[:,2]*(5*K//10**6)
        return int((a//d).min()),int(-((-a)//d).min())
    return [(get(r,U),get(r,V))for r in [p]+[p[(p@np.array(s).T>=0).all(1)]for s in slits]]
def win(n,a,b):return window(n,a*(5*K//10**6),b*(5*K//10**6))
cols=[win(U,2_978_000+j*999_900,2_978_000+(j+1)*999_900)for j in range(3)]

wide=[win(U,2_980_000+j*1_000_000,2_980_000+(j+1)*1_000_000)for j in range(3)]
def certificate(mode,loose=False,small=False):
    # At width 13.53554: if coarse cap reaches 35, saturation
    # requires a shared transverse rank. Rule out that rank.
    step=10**6
    m=(5_000_000,5_542_856) if loose else ((5_000_000,5_450_000) if small else (5_450_000,5_535_540))
    ws=ub(mode,wide if loose else cols+[win(V,140000,450000),win(V,-423000,562000)],m)
    assert ws[0][0][0]>=(2980000 if loose else 2978000)
    assert ws[0][0][1]<(5980000 if loose else 5977700)
    data=[p[1] for p in ws[1:4]]
    seats=[(b-a)//step+1 for a,b in data]
    total=sum(seats)+len(anchors(m[0],mode))
    assert total<=35
    rec=dict(interval=m,ranges=ws,capacity=seats,posts=len(anchors(m[0],mode)),raw=total)
    if not loose and total==35:
        def band(i,k):
            return data[i][0]+k*step,data[i][1]-(seats[i]-1-k)*step
        left=band(0,seats[0]-4);right=band(2,1)
        assert 140000<=left[0]<=left[1]<=450000
        assert -423000<=right[0]<=right[1]<=562000
        assert ws[-2][0][0]>=3300000 and ws[-1][0][1]<=5289900
        # The middle column needs one occupant within 1 in v of BOTH
        # flank seats. Pick its rank after seeing which right-v half.
        mid=[]
        for r in [(right[0],min(-350000,right[1])),(max(right[0],-350000),right[1])]:
            if r[0]>r[1]:continue
            for j in range(seats[1]):
                z=band(1,j)
                if z[1]-min(left[0],r[0])<step and max(left[1],r[1])-z[0]<step:
                    mid.append(dict(right=r,middle_rank=j+1,range=z))
                    break
            else:raise AssertionError
        rec.update(left=left,right=right,forced=mid)
        total-=1
    rec['upper']=total
    return rec
d14=np.array([[35,-8],[45,-6],[55,-7],
              [33,4],[43,4],[53,7],
              [32,14],[42,14],[57,17],
              [37,24],[47,24],
              [35,34],[47,34],[57,30]])
d15=np.vstack([[35,-17],d14]);d15[1,1]=-6
d12=np.array([[38,-7],[52,-3],
              [33,3],[43,10],[53,7],
              [31,13],[57,17],
              [37,23],[47,20],
              [35,34],[46,33],[57,30]])

a=np.arctan(.75)
t=np.arctan(5/12)
modes={5:d15,7:d14,11:d12}
shift=np.array([[i,j] for i in range(-5,5) for j in range(-5,5)])
shape=np.array([[35+10*i,-18+10*j]for j in range(6)for i in range(3)])
def host(mode):
    p=np.array([[x/K,y/K,t if h else 0.]for x,y,h in anchors(5530527,mode)])
    assert abs(p[:17]-G[A[3:]]).max()<1e-10
    return p
def core():
    r=q[72:].copy();r[36:,:2]+=C-L
    return r
def reconstruct(re):
    f=np.c_[re[:,0],re[:,1]+6,re[:,2]]
    return np.vstack([core(),f,f[:,[1,0,2]]*[1,1,-1]])
def uv2x(uv):return np.c_[uv@D.T,np.full(len(uv),a)]
def legal(Z,H):
    return (np.minimum(Z[:,:2],[S,T]-Z[:,:2]).min(1)>.7-1e-10)&(sat(Z,H).min(1)>=-1e-10)
def proposals(mode,kind):
    Q=host(mode)
    trial=shape.copy()
    if kind=='slip':
        q0=modes[mode]
        I,J=((q0-[30,-23])//10).T
        assert len(set(3*J+I))==len(I)
        trial[3*J+I]=q0
    P=trial[None,:,:]+shift[:,None,:]
    ok=legal(uv2x(P.reshape(-1,2)/10),Q).reshape(100,18)
    L1,L2=ok[:,:9].sum(1),ok[:,9:].sum(1)
    bound=int(L1.max()+L2.max())
    order=np.arange(100)
    ix=order if kind!='independent' else np.argsort(-L1,kind='stable')
    iy=order if kind!='independent' else np.argsort(-L2,kind='stable')
    # Each joint proposal pays every conflict-causing omission. No
    # projected/clashing seats counted. Small exact MIS on 18 choices.
    bestn=-1;dist=[]
    for i,j in zip(ix,iy):
        K=np.vstack([P[i,:9][ok[i,:9]],P[j,9:][ok[j,9:]]])
        def pick(B):
            if len(B)<2:return B
            U,V=np.triu_indices(len(B),1)
            bad=np.flatnonzero(abs(B[U]-B[V]).max(1)<10)
            if not len(bad):return B
            return max((pick(np.delete(B,r[bad[0]],axis=0))for r in (U,V)),key=len)
        B=pick(K);dist.append(len(B))
        if len(B)>bestn:
            bestn=len(B)
            rec=dict(shifts=[shift[i].tolist(),shift[j].tolist()],raw=len(K),returned=len(B),uv_tenths=B.tolist())
    rec.update(population=np.bincount(dist).tolist(),independent_ignoring_conflicts=bound)
    return np.vstack([Q,uv2x(np.array(rec['uv_tenths'])/10)]),rec
def audit(out,X,W=W,C=C):
    # Positive margins while preserving side-one squares.
    Z=np.c_[X[:,:2]*(1+2.e-7)+1.e-6,X[:,2]]
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(X,X,i,j)
    p=sat_pairs(Z,Z,i,j);V=verts(Z);wall=np.minimum(V,W-V).min()
    assert np.minimum(verts(X),C-verts(X)).min()>-1e-10 and raw.min()>-1e-10 and p.min()>1.9e-7 and wall>2.e-7
    rec=audit_control(out,Z,W)
    assert rec['n']==len(Z) and len(rec['routes'])==4 and rec['side']<W
    return dict(n=len(Z),upright=int((abs(Z[:,2])<1e-8).sum()),pairs=len(i),
        nominal_min=raw.min(),min_sat=p.min(),min_wall=wall,
        v20=rec,sha256=sha(out/rec['file']))


root=Path(__file__).parent
def run():
    assert abs(verts(q).max()-L)<1e-10
    assert len(B)==16 and len(A)==20 and len(core())==99
    assert np.abs(q[B,2]-a).max()<1e-10
    assert np.abs(q[:36,[1,0,2]]*[1,1,-1]-q[36:72]).max()<1e-10
    assert np.abs(q[72:,2]).max()<1e-10
    # Positive margins for calibration as well as gate witnesses.
    results=dict(pins=pins,source=audit(root/'source',q,L+8e-6,L),source_width=L,
                 nominal=C,gate=W,target_count=170)
    proofs={k:[certificate(j,wide,short) for j in range(12)]
            for k,wide,short in [('small',False,True),('tight',False,False),('wide',True,False)]}
    results['proofs']=proofs
    results['caps']={k:99+2*max(h['upper']for h in r)for k,r in proofs.items()}
    assert results['caps']==dict(small=167,tight=167,wide=169)
    # #25 donor post → #10, #27→13 fix U; the middle row can no longer span 3.
    d=UV[9]-UV[6]
    assert abs(d[0]-3)<1e-9 and 0<d[1]<1
    results['donor_UV_16_to_19']=d.tolist()
    results['reconstruction']={}
    for mode,P in modes.items():
        name={7:'shoulders',5:'transfer',11:'hinge'}[mode]
        H=host(mode)
        answers={}
        for kind in ['continuous','independent','slip']:
            Z,rec=proposals(mode,kind)
            ordered=reconstruct(Z)
            count=len(ordered)
            assert count==99+2*(len(H)+rec['returned'])
            if kind=='slip':
                assert count==(163 if mode==11 else 167)
                assert {tuple(row)for row in P}=={tuple(row)for row in rec['uv_tenths']}
            rec['audit']=audit(root/(name+'_'+kind),ordered)
            rec['missing']=170-count
            print(name,kind,count,rec['audit']['upright'],rec['audit']['v20']['side'])
            answers[kind]=rec
        results['reconstruction'][name]=answers
    notch=host(11)[[17]]
    gap=sat(notch,G[[0,1,2]])[0]
    assert np.all(gap<0)
    d=verts(notch)[0,:,0].max()-S
    assert abs(d-(S-5-5/13)*5/12)<1e-10 and d>.06
    results['hinge']=dict(delta=d,conflicts_original_posts=gap.tolist())
    f=root/'receipt.json'
    f.write_text(json.dumps(results,sort_keys=True,allow_nan=False,indent=2)+'\n')
    print(results['caps'],sha(f),'cpu',process_time()-tick)
if __name__=='__main__':run()

