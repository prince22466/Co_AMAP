"""n=51: reverse a rational wing, reposition two shoulders, buy back the missing slots."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
W=7.685355937288498
L=7.690355937288498
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
baseline=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
pins={baseline:'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
A=np.array([[float(r[k])for k in ('x','y','angle')] for r in csv.DictReader(baseline.open()) if r['n']=='50'])
A[:,:2]-=verts(A).min((0,1))
A[:,2]=(A[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
np.set_printoptions(precision=7,suppress=True,linewidth=150)


a=A[17,2]
T=[*range(17,27),*range(44,50)];H=[i for i in range(50) if i not in T];L0=53/7
assert np.max(abs(A[T,2]-a))<1e-12 and abs(np.tan(a)-.75)<1e-12
assert abs(verts(A).max()-L0)<1e-12
tune=2*np.arctan(7/20)
import warnings
warnings.filterwarnings('ignore',message='Unrecognized options detected')

from scipy.optimize import linprog
def axes(G):
 c=np.cos(G);s=np.sin(G)
 return np.stack((np.stack((c,s),-1),np.stack((-s,c),-1)),axis=1)
def start(w,flip=True):
 b=A.copy(); b[H,:2]=b[H,:2]+(w-L0)*(b[H,:2]>L0/2)-w/2; b[T,:2]-=L0/2
 if flip:
    b[T,2]=tune
    for i in [*range(17,23),16]:
        b[i,:2]=b[i,1::-1];b[i,2]=-b[i,2]
    for i,q in zip(range(23,27),[1.5,.5,-.5,-1.5]):
        b[i,:2]=np.array([-q,q])/2**.5;b[i,2]=np.pi/4
 return b
def templ(w,flip=True):
 b=start(w,flip)
 i,j=np.triu_indices(50,1); d=b[j,:2]-b[i,:2]
 U=axes(b[:,2]);u=np.concatenate((U[i],U[j]),axis=1);k=np.arange(len(i))
 a0=np.einsum('ijk,ik->ij',u,d);p=abs(a0).argmax(1)
 return i,j,u[k,p]*np.sign(a0[k,p])[:,None]
def fit51(flip=True,phase=0,pr=False,pad=1e-7,swap=None):
 b=start(W,flip); U=axes(b[:,2]); R=abs(U[:,0]).sum(1)*.5
 I,J,vec=templ(W,flip)
 rows=[];rhs=[];tags=[]
 for i in range(50):
    for axis in (0,1):
        for s in (-1,1):
            row=np.zeros(101);row[2*i+axis]=s;row[-1]=-.5
            rows.append(row);rhs.append(-R[i]-pad);tags.append((i,axis,s))
 for i,j,u in zip(I,J,vec):
    if swap and (i,j) in swap:u=swap[i,j]
    if np.max(abs(b[j,:2]-b[i,:2]))>2:continue
    row=np.zeros(101);row[2*i:2*i+2]=u;row[2*j:2*j+2]=-u
    rows.append(row);rhs.append(-.5*(abs(U[i]@u).sum()+abs(U[j]@u).sum())-pad)
    tags.append((int(i),int(j),*u.round(3)))
 for i in H:
    for ax in (0,1):
        k=2*i+ax;row=np.zeros(101);row[k]=1;s=np.sign(b[i,ax]);row[-1]=-s/2
        if i==16 and ax==0 and flip:continue
        if i==43 and ax==1 and flip:continue
        rows.extend([row,-row]);x=b[i,ax]-s*W/2
        x*=1+2*pad
        if flip and i in (16,43):x+=-s*phase
        rhs.extend([x,-x]);tags.extend([(i,ax,'lock+'),(i,ax,'lock-')])
 if flip:
    ### reflection-locked p=0 spine
    for i in [23,24,25,26]:
        v=np.zeros(101);v[2*i:2*i+2]=1;rows.extend([v,-v]);rhs.extend([0,0]);tags.extend([(i,'pos'),(i,'neg')])
 z=linprog(np.r_[np.zeros(100),1.],A_ub=np.asarray(rows),b_ub=np.asarray(rhs),bounds=(None,None),options=dict(presolve=False,threads=1,primal_feasibility_tolerance=1e-10,dual_feasibility_tolerance=1e-10))
 if not z.success:
    print(z.message);return
 if pr:
    for i in np.flatnonzero(z.ineqlin.marginals<-1e-8):
        print(tags[i],round(-z.ineqlin.marginals[i],4),end='; ')
    print()
 q=b.copy();q[:,:2]=z.x[:-1].reshape(-1,2)
 return z.fun,q

def gauger(B,move,pad=1e-7):
    G=np.vstack((B,[[.54,-2.53,0]]))
    U=axes(G[:,2]); i,j=np.triu_indices(51,1); d=G[j,:2]-G[i,:2]
    selected=np.max(abs(d),axis=1)<2.
    i=i[selected];j=j[selected];d=d[selected]
    u=np.concatenate((U[i],U[j]),axis=1)
    dot=np.einsum('ijk,ik->ij',u,d)
    hip=abs(np.einsum('ijk,ilk->ijl',u,U[i])).sum(2)*.5
    hjp=abs(np.einsum('ijk,ilk->ijl',u,U[j])).sum(2)*.5
    k=(abs(dot)-hip-hjp*np.where(j==50,.5,1)[:,None]).argmax(1)
    m=np.arange(len(i))
    unit=u[m,k]*np.sign(dot[m,k])[:,None]
    r=np.zeros((len(i),103))
    r[m[:,None],2*i[:,None]+np.arange(2)]=unit
    r[m[:,None],2*j[:,None]+np.arange(2)]=-unit
    r[:,-1]=np.where(j==50,hjp[m,k],0)
    rhs=-hip[m,k]-np.where(j==50,0,hjp[m,k])-pad
    vi=np.array([.20 if l in T and move else 0 for l in range(50)])
    lim=[(z-d,z+d)for z,d in zip(B[:,:2].ravel(),np.repeat(vi,2))]
    lim+=[(.20,.84),(-2.84,-2.16),(0.,1.)]
    for s,l in zip(range(23,27),[1.5,.5,-.5,-1.5]):
        for a,b,o in [(1,1,0),(-1,1,l)]:
            v=np.zeros(103);v[2*s:2*s+2]=np.array([a,b])/np.sqrt(2)
            radius=0 if a==1 else .119
            r=np.vstack((r,v,-v));rhs=np.r_[rhs,o+radius,radius-o]
    x=linprog(np.r_[np.zeros(102),-1.],A_ub=r,b_ub=rhs,bounds=lim,method='highs',options=dict(presolve=False,threads=1,primal_feasibility_tolerance=1e-10,dual_feasibility_tolerance=1e-10))
    if not x.success: print(x.message);return
    G[:,:2]=x.x[:-1].reshape(-1,2)
    return G,x.x[-1]

Q=1024000
def qv(m):return int(m)*Q//1000
def frame():
 p=[]
 for i in range(3):
    for j in range(3-i):
        x,y=qv(-3345+1000*i),qv(-3345+1000*j)
        p.extend([(x,y,qv(5)),(-x,-y,qv(5))])
 for i in range(4):
    for j in range(4-i):
        x,y=qv(-3345+1000*i),qv(3345-1000*j)
        p.extend([(x,y,qv(5)),(-x,-y,qv(5))])
 p.extend([(qv(-2345),qv(333),qv(20)),(qv(-333),qv(2345),qv(20))])
 assert len(p)==34
 return p
def regions(x,y,r):
 d=(1415*r+999)//1000+5
 p=(x+y)*707107//1000000;q=(y-x)*707107//1000000
 adm=(p+d>=0)&(abs(x)-r<=qv(3346))&(abs(y)-r<=qv(3346))
 for l in [-1500,-500,500,1500]:
    dx=np.maximum(0,abs(p)+d-qv(490))
    dy=np.maximum(0,abs(q-qv(l))+d-qv(380))
    adm&=(dx*dx+dy*dy>=qv(500)**2)
 rat=adm.copy()
 for X,Y,m in frame():
    dx=abs(x-X)+r;dy=abs(y-Y)+r
    adm&=np.maximum(dx-Q//2+m,0)**2+np.maximum(dy-Q//2+m,0)**2>=qv(500)**2
    mx=np.maximum(dx,dy)+m
    mr=np.maximum(abs(351*(x-X)+280*(y-Y)),abs(351*(y-Y)-280*(x-X)))+631*(r+m)
    rat&=(mx*898>=449*Q+631*qv(995))|(mr*2>=449*qv(995)+631*Q)
 rat&=adm
 u=(351*x+280*y)//449;v=(351*y-280*x)//449
 um=u-d;up=u+d;vm=v-d;vp=v+d
 good=(um>=qv(840))&(up<=qv(2690))&(vm>=qv(-1800))&(vp<=qv(1480))
 good&=(um>qv(1713))|(vp<=qv(1250))
 good&=(up<qv(1713))|(vm>=qv(-1680))
 ok=(um>=qv(875))&(up<=qv(2410))&(vm>=qv(-1480))&(vp<=qv(1160))
 ok&=(um>qv(1670))|(vp<=qv(900))
 ok&=(up<qv(1845))|(vm>=qv(-1350))
 return adm,rat,good,ok,u,v
def cover():
 z=np.array([[0,0]],np.int64);r=4*Q;log=[]
 while r>=125:
    adm,rat,good,ok,u,v=regions(z[:,0],z[:,1],r)
    live=(adm&~good)|(rat&~ok)
    log.append([r,len(z),int(adm.sum()),int(rat.sum()),int((adm&~good).sum()),int((rat&~ok).sum())])
    if not np.any(live):return log
    z=z[live]
    if r==125 or len(z)>200000:
        print(log)
        for mask in [adm&~good,rat&~ok]:
            if np.any(mask):
                print('u v', np.min(u[mask])/Q,np.max(u[mask])/Q,np.min(v[mask])/Q,np.max(v[mask])/Q)
                print(np.c_[u[mask],v[mask]][::max(1,mask.sum()//10)]/Q)
        raise ValueError('open')
    r//=2;z=(z[:,None,:]+np.array([[-r,-r],[r,-r],[-r,r],[r,r]])).reshape(-1,2)

def verify_region(b):
    ref=np.array(frame(),float)/Q
    mat=np.max(np.abs(b[H,None,:2]-ref[None,:,:2]),axis=2)<=ref[None,:,2]
    assert mat.sum()==34
    assert np.min(mat.sum(axis=0))==np.min(mat.sum(axis=1))==1
    assert np.max(abs(b[H,2]))<1e-10
    p,q=((b[:,0]+b[:,1])/2**.5,(b[:,1]-b[:,0])/2**.5)
    assert np.max(abs(p[23:27]))<.01 and np.max(abs(q[23:27]-[1.5,.5,-.5,-1.5]))<.12
    assert np.max(abs(b[23:27,2]-np.pi/4))<1e-12
    for i,sgn in [(17,-1),(44,1)]:
        assert min(sgn*p[i:i+6])>.9 and np.max(abs(b[i:i+6,2]-sgn*tune))<1e-12

def audit(root,name,b,w):
    i,j=np.triu_indices(len(b),1);sat=sat_pairs(b,b,i,j)
    p=b.copy();p[:,:2]+=w/2
    wall=min(verts(p).min(),w-verts(p).max())
    assert min(sat.min(),wall)>9e-8
    rr=audit_control(root/name,p,w)
    assert rr['n']==len(b) and len(rr['routes'])==4
    return dict(v20=rr,pairs=len(i),minimum_gap=sat.min(),wall=wall,sha256=sha(root/name/rr['file']))
def probe(b,s):
    p=b[-1,:2];U=axes(b[:,2]);z=b[:-1,:2]-p
    dirs=np.concatenate((U[:-1],np.repeat(U[-1:],50,axis=0)),axis=1)
    D=abs(np.einsum('ijk,ik->ij',dirs,z))
    R=abs(np.einsum('ijk,ilk->ijl',dirs,U[:-1])).sum(2)*.5
    R+=s*abs(dirs).sum(2)*.5
    g=(D-R).max(1)
    return dict(center=p.tolist(),side=s,minimum_gap=g.min(),wall=W/2-max(abs(p))-s/2,
                conflicts=[int(i) for i in np.flatnonzero(g<0)])
def comparison(q):
    g=probe(q,1.)
    assert len(g['conflicts'])>0
    return g
def arithmetic():
    # 1 in these tests = 10^-3 physical units.
    z,h=995,851
    assert (2*h-z)**2*2<1000**2 and z*1004<1000**2
    assert 1160+1480<min(3*z,z+2*h)
    for cut,alo,ahi,elo,ehi,rlo,rhi in [(1670,840,1713,-1800,1250,-1480,900),
                                        (1845,1713,2690,-1680,1480,-1350,1160)]:
        assert max(cut-875,2410-cut)<z
        l,r=(875,cut) if cut==1670 else (cut,2410)
        assert max(ahi-l,r-alo)<h
        assert max(rhi-elo,ehi-rlo)<2*z+h
    assert 707107**2*2>10**12>707106**2*2
    assert 7071067**2*2<10**14<7071068**2*2
    assert 1415**2>2*1000**2 and 351**2+280**2==449**2
    assert (4*Q*2)*3<4*10**7
def main():
    global tune
    directory=Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent
    i,j=np.triu_indices(50,1)
    raw=start(W,False)
    for k in [*range(17,23),16]:
        raw[k,:2]=raw[k,1::-1];raw[k,2]=-raw[k,2]
    gaps=sat_pairs(raw,raw,i,j)
    clashes=[[int(k),int(l),g]for k,l,g in zip(i,j,gaps) if g<-1e-9]
    assert len(clashes)==3
    result=dict(board='94d14e0',source_width=verts(A).max(),pins=pins,threshold=W,incumbent=L,
        angle=tune,raw_mirror_conflicts=clashes,lost_in_forced_deletion=[20,21],
        score_change=0,arms={})
    arms=result['arms']
    # Unchanged rigid packing: tiny uniform center clearance only, then send all wall banks outward.
    original=start(W,False)
    original[T,:2]*=1.0000002
    original[H,:2]-=np.sign(original[H,:2])*(W/2-abs(original[H,:2]))*2e-7
    arms['rigid']=audit(directory,'rigid',original,W)
    deletion=original.copy()
    for k in [*range(17,23),16]:
        deletion[k,:2]=deletion[k,1::-1];deletion[k,2]=-deletion[k,2]
    arms['mirror48']=audit(directory,'mirror48',np.delete(deletion,[20,21],0),W)
    # Exact 3/4 compared with rational relieving angle: same doubled shoulder and spine.
    fixed=tune
    tune=a
    larger,q0=fit51(True,.02)
    tune=fixed
    arms['orig_bearing']=audit(directory,'orig_bearing',q0,larger)
    w,q=fit51(True,.02)
    assert w<W
    arms['compact']=audit(directory,'compact',q,w)
    q[H,:2]+=(W-w)*.5*np.sign(q[H,:2])
    for move in [False,True]:
        g,s=gauger(q,move)
        verify_region(g[:-1])
        name='registered'if not move else 'coupled'
        arms[name]=audit(directory,name,g[:-1],W)
        gauge=probe(g,s)
        assert min(gauge['minimum_gap'],gauge['wall'])>9e-8
        arms[name].update(gauge=gauge,unit_attempt=comparison(g))
    result['certificate']=cover()
    assert result['certificate'][-1][-2:]==[0,0]
    arithmetic()
    for k,v in arms.items():
        print(k,v['v20']['n'],v['v20']['side'],v.get('gauge'))
    (directory/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('cpu',process_time()-tick)
    assert process_time()-tick<100
if __name__=='__main__':main()

