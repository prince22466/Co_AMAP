"""Planar signed-face stress certificates for simultaneous mobile n86 centers."""
import argparse, csv, hashlib, itertools, json, math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from ..ultra_318.strike import verts,validate,V20
from ..ultra_58_crossweave.receipt import audit as v20_audit
from ..ultra_58_crop.crop import BASE

N=86; TARGET=9.815535407; PY=math.pi/2
AT=(0.,40.4737267,54.7392898,54.4590485)
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def nominal():
    rows=sorted((r for r in csv.DictReader(open('submission_13.csv')) if r['n']==str(N)),key=lambda r:int(r['square_id']))
    Q=np.array([[float(r[k]) for k in ('x','y','angle')] for r in rows])
    mod=np.rad2deg(Q[:,2])%90
    rg=np.argmin(np.abs((mod[:,None]-np.array(AT)+45)%90-45),axis=1)
    A=np.deg2rad(AT)
    P=np.c_[Q[:,:2],A[rg]]
    D=verts(P).reshape(-1,2).min(axis=0);P[:,:2]-=D;Q[:,:2]-=D
    return Q,P,rg,A

def baseface(P,rg,cutoff=.001):
    pair=[]
    for i,j in itertools.combinations(range(N),2):
        vs=P[j,:2]-P[i,:2]
        if np.linalg.norm(vs)>1.51:continue
        C=[]
        for z in [i,j] if rg[i]!=rg[j] else [i]:
            w=i+j-z
            for q in range(2):
                psi=P[z,2]+q*PY
                u=np.array([math.cos(psi),math.sin(psi)])
                a=1 if vs@u>=0 else -1
                u*=a
                t=np.array([-u[1],u[0]])
                delta=P[w,2]-psi
                h=.5*(1+abs(math.cos(delta))+abs(math.sin(delta)))
                C.append(dict(i=i,j=j,owner=z,other=w,q=q,sgn=a,normal=u,tangent=t,delta=delta,
                              score=float(u@vs-h),b=float(t@vs),h=h))
        C.sort(key=lambda c:(-c['score'],c['owner'],c['q']))
        z=C[0]
        if z['score']>cutoff:continue
        z['alt']=[(c['owner'],c['q'],c['score']) for c in C[1:]]
        pair.append(z)
    return pair

def system(P,rg,pairs,mode,th,rho,unique=None):
    if mode=='fixed':key=np.full(N,-1)
    elif mode=='cohort':key=rg-1
    elif mode in ('elastic','independent'):
        key=np.full(N,-1);key[rg>0]=np.arange(np.sum(rg>0))
    M=int(key.max()+1); S=2*N; R=[];H=[];META=[]
    def add(row,h,meta):
        R.append(row);H.append(h);META.append(meta)
    for i in range(N):
        a=P[i,2]
        h=.5*(abs(math.cos(a))+abs(math.sin(a)))
        d=.5*(-math.sin(a)+math.cos(a)) if key[i]>=0 else 0
        for axis in (0,1):
            for sign in (-1,1):
                row=np.zeros(S+1+M);row[2*i+axis]=sign
                if sign<0:row[S]=1
                if key[i]>=0:row[S+1+key[i]]=-d
                err=math.sqrt(2)/4*th**2 if key[i]>=0 else 0
                add(row,h-err,['wall',i,axis,sign,h,d,err])
    for c in pairs:
        i,j,z,w=c['i'],c['j'],c['owner'],c['other']
        Dz,Dw=key[z],key[w]
        if unique is not None:
            e=unique
            def safe(a,q,score):
                v=i+j-a
                dt=th*int(rg[a]>0)
                df=0. if mode=='cohort' and rg[a]==rg[v] else th*(int(rg[a]>0)+int(rg[v]>0))
                phi=P[a,2]+q*PY;d0=P[j,:2]-P[i,:2]
                b0=abs(np.array([-math.sin(phi),math.cos(phi)])@d0)
                c,s=math.cos(P[v,2]-phi),math.sin(P[v,2]-phi)
                # The nominal smooth branch is a global lower support bound.
                fp=.5*(-(1 if c>=0 else -1)*s+(1 if s>=0 else -1)*c)
                dc=.5*(abs(c)+abs(s)-1)
                f_loss=min(dc,abs(fp)*df+math.sqrt(2)/4*df**2)
                return score+e+b0*math.sin(dt)+f_loss+2e-8<0
            if not all(safe(*a) for a in c['alt']):continue
        # Same-cohort faces share their true normals in cohort mode. In elastic
        # mode the rows refer to the designated owner only (conditional).
        u,dl,b=c['normal'],c['delta'],c['b']
        if mode=='independent' and rg[i]==rg[j]>0:
            # Even with two independently rotated owner axes, put the frame at
            # their midpoint. The true support reserve over 1 pays for the
            # tangential shift to this frame, so either actual owner suffices.
            assert unique is not None
            T=abs(b)+rho+float(np.linalg.norm(P[j,:2]-P[i,:2]))*th+2e-8
            if T>math.cos(th)-math.sin(th):continue
            k=.5*(math.cos(th)-math.sin(th)-T)*(math.sin(th)/th if th else 1.)
            err=rho*th+abs(b)*th**3/6.
            for si in [-1,1]:
                row=np.zeros(S+1+M);row[2*i:2*i+2]=-u;row[2*j:2*j+2]=u
                row[S+1+Dz]+=b/2+si*k;row[S+1+Dw]+=b/2-si*k
                add(row,1-err,['mid',i,j,z,c['q'],c['sgn'],si,0,1.,k,b,err,c['score'],c['alt']])
            continue
        ss=math.sin(dl);cs=math.cos(dl)
        signs=[(s,t) for s in ([1,-1] if abs(cs)<1e-10 and Dz!=Dw else [1 if cs>=0 else -1])
                     for t in ([1,-1] if abs(ss)<1e-10 and Dz!=Dw else [1 if ss>=0 else -1])]
        for sc,st in signs:
            f0=.5*(1+sc*cs+st*ss);f1=.5*(-sc*ss+st*cs)
            row=np.zeros(S+1+M);row[2*i:2*i+2]=-u;row[2*j:2*j+2]=u
            if Dz>=0:row[S+1+Dz]+=b+f1
            if Dw>=0:row[S+1+Dw]-=f1
            dth=(int(Dz>=0)+int(Dw>=0))*th if Dz!=Dw else 0.
            thz=th if Dz>=0 else 0.
            err=math.sqrt(2)/4*dth**2+rho*thz+abs(b)*thz**3/6.
            add(row,f0-err,['edge',i,j,z,c['q'],c['sgn'],sc,st,f0,f1,b,err,c['score'],c['alt']])
    return np.array(R),np.array(H),META

def dual(P,rg,edges,mode,th,rho,unique=None):
    R,H,M=system(P,rg,edges,mode,th,rho,unique)
    k=2*N;cnt=R.shape[1];c=np.zeros(cnt);c[k]=1
    # Certificate optimization, no primal centres produced or saved.
    B=np.c_[R.T,*[np.eye(cnt)[:,j]*d for j in range(k+1,cnt) for d in (-1,1)]]
    q=np.r_[H,np.full(2*(cnt-k-1),-th)]
    z=linprog(-q,A_eq=B,b_eq=c,bounds=(0,None),method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
    if not z.success:return dict(error=str(z.message))
    sw=np.maximum(z.x[:len(H)],0);r=c-R.T@sw
    # Explicit outward allowances for a verifiable residual, not solver status.
    value=float((sw@H-th*np.abs(r[k+1:]).sum())/(1+np.abs(r[:k+1]).sum())-2.e-8)
    return dict(bound=value,dual_nonzero=int(np.sum(sw>0)),rows=int(len(H)),max_residual=float(abs(r).max()),
                stress=[(M[i],float(sw[i])) for i in np.flatnonzero(sw>0)],mode=mode,
                theta_rad=th,tangential_radius=rho,forced_displacement_radius=unique,cutoff=float(max(a['score'] for a in edges)),
                tilt_axes=[int(x) for x in rg],edge_count=len(set((a[1],a[2]) for a in M if a[0] in ('edge','mid'))))

CASES=(
 ('frozen_limit','fixed',0.,.04,None),
 ('forced_individual_1deg','independent',1.,.05,.05),
 ('forced_individual_1p25deg','independent',1.25,.03,.03),
 ('forced_individual_1p5deg','independent',1.5,.02,.02),
 ('forced_unresolved_frontier','independent',1.25,.04,.04),
 ('selected_individual_1deg','elastic',1.,.04,None),
 ('selected_three_free_cohorts_2deg','cohort',2.,.04,None),
 ('selected_unresolved_frontier','elastic',2.,.04,None),
)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path);args=parser.parse_args()
    d=args.folder;d.mkdir(exist_ok=True,parents=True)
    assert sha('submission_13.csv')==BASE and sha('autoresearch/common/official_v20.ipynb')==V20
    Q,P,rg,A=nominal()
    x=Q.copy();x[:,:2]-=x[:,:2].mean(axis=0);x[:,:2]*=1+2.5e-7
    V=verts(x).reshape(-1,2);x[:,:2]+=5.e-6-V.min(axis=0);L0=float(np.max(np.ptp(V,axis=0))+1.e-5)
    dd=d/'control';dd.mkdir(exist_ok=True,parents=True)
    f=validate(dd,x,86,L0)
    positive=dict(file='control/'+f['file'],bound=L0,**v20_audit(dd/f['file'],L0))
    positive['file_sha']=sha(d/positive['file'])
    E=baseface(P,rg,.008)
    out=dict(L=TARGET,baseline_sha=BASE,v20=V20,width=float(np.ptp(verts(Q).reshape(-1,2),axis=0).max()),
             nominal_degrees=AT,cohort_counts=np.bincount(rg).tolist(),control=positive,cases={})
    for name,m,t,r,unique in CASES:
        D=dual(P,rg,E,m,math.radians(t),r,unique)
        assert 'bound' in D,D
        D['theta_deg']=t
        D['target_excluded_by_this_bound']=bool(D['bound']>TARGET)
        D['stress_labels']=sorted(set(x for row,_ in D['stress'] for x in (row[1:3] if row[0]!='wall' else row[1:2])))
        del D['tilt_axes']
        print(name,D['bound'],len(D['stress_labels']),D['dual_nonzero'],flush=True)
        out['cases'][name]=D
    (d/'stress.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
