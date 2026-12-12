"""Whole-corner removal with independent continuous replacement poses."""
from pathlib import Path
import argparse,collections,hashlib,itertools,json,math,time
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_flow
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from ..ultra_101_chambers import chambers as old

L=10.530533906; M=L/2; TH=np.pi/4; TURN=np.deg2rad(.06)
RADIUS=.025; ZONE=.56; G=2.5e-6; PITCH=1-5e-6
CORN=(-2,-2),(-2,2),(2,2),(2,-2)
IJ=np.array(list(itertools.product(range(-2,3),repeat=2)))
C0=IJ@old.axes(TH)+M

def masks():
    for z in itertools.product((0,1,3),repeat=4):
        if sum(t>0 for t in z)<2:continue
        if z!=min(y[i:]+y[:i] for y in (z,z[::-1]) for i in range(4)):continue
        yield z

def parts(z):
    removed=np.zeros(25,dtype=bool)
    for u,c in zip(z,CORN):
        if u:removed |= np.abs(IJ-c).sum(axis=1)<=(u==3)
    assert removed.sum()==sum(z)
    return ~removed,removed

def backbone(keep,lo,hi):
    m=(np.asarray(lo)+hi)*.5;r=(np.asarray(hi)-lo)*.5
    # Any actual square in this common translation/turn box contains
    # the returned square. Triangle inequality on actual edge normals.
    half=.5-np.linalg.norm(r)-(np.linalg.norm(IJ[keep],axis=1)+np.sqrt(.5))*TURN-G
    return np.c_[C0[keep]+m,half,half,np.full(sum(keep),TH)]

def lines():
    p=np.r_[L-.99998-9*PITCH,np.linspace(L-10+.024,.976,12),.99998]
    return np.unique(p)[:,None]+PITCH*np.arange(10)

def pareto_rows(R,axis):
    X=lines();sets=[]
    for x in X:
        O=old.open_segments(R,x,axis,L)
        sets.append((sum(s[3] for s in O),x,O))
    return sorted(sets,key=lambda a:a[0])

def edge_boxes(A,B):
    out=[];boxes=[]
    for u,(p,a,b,n) in enumerate(A):
        for v,(q,c,d,m) in enumerate(B):
            if not(a-G<=q<=b+G and c-G<=p<=d+G):continue
            lo=[max(p-.5,c+.5)-G,max(q-.5,a+.5)-G]
            hi=[min(p+.5,d-.5)+G,min(q+.5,b-.5)+G]
            if all(i<=j for i,j in zip(lo,hi)):
                out.append((u,v));boxes.append([lo,hi])
    return out,np.array(boxes).reshape(-1,2,2)

def forbid_boxes(B,Q):
    # Positive exactly when every upright center in this rectangle
    # overlaps the same robust obstacle by ordinary separating axes.
    if not len(B):return np.zeros((0,len(Q)),dtype=bool)
    m=B.mean(axis=1);r=(B[:,1]-B[:,0])*.5
    D=m[:,None,:]-Q[None,:,:2]
    V=np.c_[np.cos(Q[:,4]),np.sin(Q[:,4])]
    W=np.c_[-V[:,1],V[:,0]];tt=np.abs(V).sum(axis=1)
    p=np.max(abs(D)+r[:,None,:],axis=2)
    a=abs(np.einsum('mqi,qi->mq',D,V))+r@abs(V).T
    b=abs(np.einsum('mqi,qi->mq',D,W))+r@abs(W).T
    return (p<.5+Q[:,2]*tt-G)&(np.maximum(a,b)<Q[:,2]+.5*tt-G)

def sharp_edges(A,B,R):
    e,s=edge_boxes(A,B)
    if not len(s):return [],s
    centers=s.mean(axis=1)
    # Cover all four subboxes of a fixed marker's center rectangle by
    # possibly different configuration-space obstacles.
    block=np.ones(len(s),dtype=bool)
    for a,b in itertools.product((0,1),repeat=2):
        lo=np.c_[s[:,0 if a==0 else 1,0],s[:,0 if b==0 else 1,1]]
        hi=lo.copy()
        lo[:,0]=s[:,0,0] if not a else centers[:,0]
        lo[:,1]=s[:,0,1] if not b else centers[:,1]
        hi[:,0]=centers[:,0] if not a else s[:,1,0]
        hi[:,1]=centers[:,1] if not b else s[:,1,1]
        block &= forbid_boxes(np.stack((lo,hi),axis=1),R).any(axis=1)
    return [p for p,q in zip(e,block) if not q],s[~block]

def flow_edges(A,B,edges):
    o=len(A);p=len(B);C=np.zeros((o+p+2,o+p+2),dtype=np.int32)
    C[0,1:o+1]=[x[3] for x in A];C[o+1:-1,-1]=[x[3] for x in B]
    for i,j in edges:C[1+i,1+o+j]=1
    return int(maximum_flow(csr_array(C),0,o+p+1).flow_value)

def common_segments(R):
    x=pareto_rows(R,0);y=pareto_rows(R,1)
    best=(101,None,None)
    for a,b in itertools.product(x[:5],y[:5]):
        F=old.flow(R,a[1],b[1],L)
        if F<best[0]:best=F,a[1],b[1]
    if best[0]>=76:
        F,a,b=best
        A=old.open_segments(R,a,0,L);B=old.open_segments(R,b,1,L)
        E,_=sharp_edges(A,B,R)
        best=flow_edges(A,B,E),a,b
    return best

def central(keep,budget=95):
    q=[([-RADIUS]*2,[RADIUS]*2)];closed=[];open_=[];scanned=0
    while q:
        lo,hi=q.pop();scanned+=1
        R=backbone(keep,lo,hi)
        F,X,Y=common_segments(R)
        proof=dict(lo=lo,hi=hi,cap=F,x=X.tolist(),y=Y.tolist())
        if F<76:closed.append(proof);continue
        if max(np.subtract(hi,lo))<=.0062500001 or scanned+len(q)+2>budget:
            open_.append(proof);continue
        i=int(np.argmax(np.subtract(hi,lo)));m=(lo[i]+hi[i])*.5
        lo1=lo.copy();lo1[i]=m;hi1=hi.copy();hi1[i]=m
        q.extend(((lo,hi1),(lo1,hi)))
    return dict(nodes=scanned,closed=closed,unresolved=open_)

def core_collide(Q,R):
    # A robust inner obstacle overlap is sufficient to discard pose box.
    k=cKDTree(R[:,:2]).query_ball_tree(cKDTree(Q[:,:2]),1.42)
    i=np.repeat(np.arange(len(k)),list(map(len,k)));j=np.concatenate(k).astype(int)
    if not len(i):return np.zeros(len(Q),dtype=bool)
    P=R[i];U=Q[j];D=U[:,:2]-P[:,:2]
    a=P[:,4];b=U[:,4];da=abs(np.cos(a-b))+abs(np.sin(a-b))
    A=np.stack((np.cos(a),np.sin(a)),axis=1);B=np.stack((np.cos(b),np.sin(b)),axis=1)
    inner=lambda v,w:abs(np.sum(v*w,axis=1))
    turn=lambda v: np.stack((-v[:,1],v[:,0]),axis=1)
    p=np.maximum(inner(D,A),inner(D,turn(A)))
    q=np.maximum(inner(D,B),inner(D,turn(B)))
    ok=(P[:,2]+U[:,2]*da-p>G)&(U[:,2]+P[:,2]*da-q>G)
    bad=np.zeros(len(Q),dtype=bool);bad[j[ok]]=True;return bad

def mobile(deleted,R,lo,hi,step=.15,nt=12):
    # The zones follow the nominal corner tip centers, with offset
    # tolerance for the same common translation/turn as the backbone.
    D=C0[deleted]
    q0=ZONE+np.max(abs(np.r_[lo,hi]))+np.sqrt(8)*TURN+G
    cuts=np.linspace(.5,L-.5,math.ceil((L-1)/step)+1)
    hc=.5*np.diff(cuts)[0]
    xy=np.array(list(itertools.product(cuts[:-1]+hc,repeat=2)))
    ii=np.min(np.max(abs(xy[:,None,:]-D[None,:,:]),axis=2),axis=1)<=q0+hc+G
    xy=xy[ii]
    t=np.linspace(0.,np.pi*.5,nt+1);ht=.5*np.diff(t)[0];t=t[:-1]+ht
    xx=np.repeat(xy,len(t),axis=0);tt=np.tile(t,len(xy))
    cells=np.repeat(np.arange(len(xy)),len(t))
    hh=.5-np.sqrt(2)*hc-np.sqrt(.5)*ht-G
    Q=np.c_[xx,np.full((len(xx),2),hh),tt]
    good=~core_collide(Q,R)
    # Wall comparison uses the minimum possible exact support over a
    # bearing bin, plus the most favorable center coordinates.
    h=.5*np.minimum(np.cos(tt-ht)+np.sin(tt-ht),np.cos(tt+ht)+np.sin(tt+ht))
    possible=np.all((xx+hc>=h[:,None]-G)&(xx-hc<=L-h[:,None]+G),axis=1)
    good&=possible
    return Q[good],cells[good],xy,hc

def loss(Q,axis,z,a,b):
    # Length of each guaranteed inner square's intersection with the
    # open backbone compartment. Lower bound, not fitted tile overlap.
    w=Q[:,4];C=np.c_[np.cos(w),-np.sin(w)]
    S=np.c_[np.sin(w),np.cos(w)]
    A,B=(C,S) if axis==0 else (S,C)
    P=(z-Q[:,axis])[:,None]*A
    aa=(-Q[:,2:4]-P)/B;bb=(Q[:,2:4]-P)/B
    lo=np.maximum(a,Q[:,1-axis]+np.minimum(aa,bb).max(axis=1)+G)
    h=np.minimum(b,Q[:,1-axis]+np.maximum(aa,bb).min(axis=1)-G)
    return np.maximum(0,h-lo)

def geometric_model(keep,deleted,lo,hi,time_limit=2.5,plant=None,presolve=False,save_plant=None):
    R=backbone(keep,lo,hi)
    Q,cell,xy,hc=mobile(deleted,R,lo,hi)
    X=pareto_rows(R,0);Y=pareto_rows(R,1)
    z0,a,b=common_segments(R)
    if z0<76:return dict(state='strike_pruned',cap=z0)
    q=len(Q);i=[];j=[];v=[];ub=[];lb=[];nx=q
    assigned=[]
    if plant is not None:
        P,U=plant
        for w in P:
            choices=np.flatnonzero(np.all(abs(Q[:,:2]-w[:2])<=hc+1.e-8,axis=1) &
                (abs(Q[:,4]-w[2])<=np.pi/48+1.e-9))
            assert len(choices),(w, np.min(np.max(abs(Q[:,:2]-w[:2]),axis=1)))
            assigned.append(int(choices[0]))
    def row(cols,weights,up,down=-np.inf):
        i.extend([len(ub)]*len(cols));j.extend(cols);v.extend(weights);ub.append(up);lb.append(down)
    def new(c):
        nonlocal nx
        p=nx;nx+=c;return np.arange(p,nx)
    # Center-cell clique capacities. Cover with overlapping axis-aligned
    # windows of 6x3 cells; furthest possible centers <1 (diameter).
    dx=2*hc
    for f in range(len(xy)):
        dd=xy-xy[f]
        for k,m in ((6,3),(3,6),(4,5),(5,4)):
            if np.hypot(k*dx,m*dx)>=1-2*G:continue
            ids=np.flatnonzero(np.all(dd>=-G,axis=1)&(dd[:,0]<(k-.5)*dx)&(dd[:,1]<(m-.5)*dx))
            hit=np.flatnonzero(np.isin(cell,ids))
            if len(hit):row(hit.tolist(),[1.]*len(hit),1.)
    row(list(range(q)),[1.]*q,float(sum(deleted)),float(sum(deleted)))
    # Multiple independent choices of ten strikes. A real layout has
    # a marker assignment in EACH phase; assignments need not agree.
    def midlined(T,base):
        seen=set();U=[]
        for item in ([base] if base is not None else [])+[T[i][1] for i in (0,1,2,4,7,10,13)]:
            k=tuple(item)
            if k not in seen:U.append(item);seen.add(k)
        return U
    H=midlined(X,a);V=midlined(Y,b)
    for phase,(x,y) in enumerate(zip(H,V)):
        A=old.open_segments(R,x,0,L);B=old.open_segments(R,y,1,L)
        if phase==0:
            # Each upright owns one distinct intersection marker.
            edges,boxes=sharp_edges(A,B,R)
            ji=new(len(edges));row(ji.tolist(),[1.]*len(ji),76.,76.)
            if plant is not None:
                tags={}
                for w in U:
                    opts=[]
                    for t,(left,right) in enumerate(edges):
                        if np.all(w[:2]>=boxes[t,0]) and np.all(w[:2]<=boxes[t,1]):opts.append(int(ji[t]))
                    assert opts, (w,phase, len(edges))
                    m=next((r for r in opts if r not in tags),None)
                    assert m is not None,(opts,w,tags)
                    tags[m]=w.tolist();assigned.append(m)
            # Any replacement pose box whose guaranteed inner tile
            # blocks all centers assigned a marker forbids that marker.
            dead=forbid_boxes(boxes,Q)
            for e in range(len(edges)):
                for h in np.flatnonzero(dead[e]):
                    row([int(ji[e]),int(h)],[1.,1.],1.)
        for axis,ss in enumerate((A,B)):
            kk=new(len(ss)) if phase else None
            if phase:
                row(kk.tolist(),[1.]*len(kk),76.,76.)
                if plant is not None:
                    for w in U:
                        opts=[k for k,(z,a,b,n) in zip(kk,ss)
                              if abs(w[axis]-z)<.5 and a<=w[1-axis]-.5+G and b>=w[1-axis]+.5-G]
                        assert opts,(w,phase,axis)
                        assigned.append(int(opts[0]))
            for l,(z,a,b,n) in enumerate(ss):
                hit=kk[l:l+1] if phase else [ji[t] for t,e in enumerate(edges) if e[axis]==l]
                if not len(hit):continue
                S=loss(Q,axis,z,a,b);ix=np.flatnonzero(S>0)
                scale=4096
                W=np.floor(scale*S[ix]).astype(int)
                row(list(hit)+ix.tolist(),[scale]*len(hit)+W.tolist(),math.ceil(scale*(b-a+G)))
    # Redundant single cell rows also cover isolated/chopped sampled cells.
    # All mobiles and intersection arcs are binary; unary capacities
    # are integer, implicitly upper bounded by their chord lengths.
    low=np.zeros(nx);high=np.full(nx,10.);high[:q]=1.
    high[ji]=1.
    A=coo_matrix((np.array(v), (np.array(i),np.array(j))),shape=(len(ub),nx)).tocsc()
    if plant is not None:
        yy=np.bincount(assigned,minlength=nx);v=A@yy
        over=np.flatnonzero(v>np.array(ub)+1.e-8);under=np.flatnonzero(v<np.array(lb)-1.e-8)
        print('PLANT bad rows',len(over),len(under),len(np.flatnonzero(yy>high)))
        for k in over[:8]:
            terms=[(int(h),float(A[k,h])) for h in A.getrow(k).indices if yy[h]]
            print(k, ub[k], v[k], terms)
        assert not(len(over) or len(under) or np.any(yy>high)), 'owned control violated model'
        assert np.all(v<=ub) and np.all(v>=lb) and np.all(yy>=0) and np.all(yy==np.rint(yy))
        if save_plant is not None:
            np.savez_compressed(save_plant,data=A.data.astype(np.int64),indices=A.indices,indptr=A.indptr,
                shape=np.array(A.shape),lower=np.array(lb),upper=np.array(ub),high=high.astype(np.int64),x=yy.astype(np.int64))
        if not presolve:
            return dict(state='explicit_integer_plant_verified',cap=z0,q=q,size=list(A.shape),nnz=int(A.nnz))
    res=milp(np.r_[np.zeros(q),np.zeros(nx-q)],integrality=np.ones(nx),
             bounds=Bounds(low,high),constraints=LinearConstraint(A,np.array(lb),np.array(ub)),
             options={'time_limit':time_limit,'mip_rel_gap':0,'presolve':presolve})
    return dict(state={0:'relaxed_feasible',1:'budget',2:'milp_infeasible'}.get(res.status,'other'),
        cap=z0,q=q,size=[int(x) for x in A.shape],nnz=int(A.nnz),x=H[0].tolist(),
        y=V[0].tolist(),message=res.message)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--cap-only',action='store_true');p.add_argument('--reuse-cap',type=Path)
    args=p.parse_args();d=args.directory;d.mkdir(parents=True,exist_ok=True)
    assert hashlib.sha256(Path('submission_13.csv').read_bytes()).hexdigest()==old.BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==old.V20
    report={'L':L,'radius':RADIUS,'spindeg':float(np.rad2deg(TURN)),'zone':ZONE,'patterns':[],'joint':[]}
    def save(): (d/'report.json').write_text(json.dumps(report,separators=(',',':'))+'\n')
    if args.reuse_cap is not None:report['patterns']=json.loads(args.reuse_cap.read_text())['patterns']
    for z in ([] if args.reuse_cap is not None else masks()):
        keep,deleted=parts(z)
        C=central(keep)
        report['patterns'].append(dict(mask=z,**C));save()
        print('mask',z,C['nodes'],len(C['closed']),len(C['unresolved']),
             max(v['cap'] for v in C['closed']+C['unresolved']),flush=True)
    if not args.cap_only:
        for z in masks():
            keep,deleted=parts(z)
            F,_,_=common_segments(backbone(keep,[0.,0.],[0.,0.]))
            if F<76:continue
            for rad in (0.,.025):
                a=geometric_model(keep,deleted,[-rad]*2,[rad]*2)
                report['joint'].append(dict(mask=z,rad=rad,**a));save();print('joint',z,rad,a,flush=True)
    save()
if __name__=='__main__':main()
