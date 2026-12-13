"""Quarter-turn ownership closure. Frozen n37, W=6.605. All proof pruning is integer arithmetic."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,csv,io,json,hashlib,time,math,collections,itertools
from fractions import Fraction as F
import numpy as np
import mpmath as mp
import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
from pathlib import Path
iv=mp.iv;iv.dps=55;I=iv.mpf;S=10**7;G=2**24; LIM=8;W=F(1321,200);H=I(1321)/400
def need(k,m):
    if not k:raise ValueError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def lo(x):return math.floor(float(x.a))-1
def hi(x):return math.ceil(float(x.b))+1
def infR(f):return I(f.numerator)/f.denominator
def ref(path):
    need(sha(path.read_bytes())=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','source hash')
    with path.open()as f:
        h=f.readline();rr=[]
        for line in f:
            n=int(line.split(',',2)[1])
            if n==37:rr.append(next(csv.DictReader([h,line])))
            if len(rr)==37:break
    need([int(r['square_id'])for r in rr]==list(range(37)), 'source ordering')
    return rr
def routes(rr):
    s=io.StringIO();ww=csv.DictWriter(s,fieldnames=('id','n','square_id','x','y','angle'));ww.writeheader();ww.writerows(rr);data=s.getvalue()
    out={}
    for k,fmt in [('raw',None),('round_trip','round_trip'),('default',None)]:
        zz=rr if k=='raw'else list(csv.DictReader(io.StringIO(pd.read_csv(io.StringIO(data),float_precision=fmt).to_csv(index=False))))
        _,_,side,msg=metric(len(zz),zz);out[k]=[str(side),msg]
    return out
def reach(g,bad,mask):
    # Return the minimum ownership closure for each doubled root if feasible.
    out={}
    while mask:
        q=mask&-mask;mask-=q;i=q.bit_length()-1
        visited=q;front=q;ok=True
        while front:
            u=front&-front;front-=u;j=u.bit_length()-1
            if (bad&u)or(g[j]&q):ok=False;break
            extra=g[j]&~visited;visited|=extra;front|=extra
        if ok:out[i]=visited
    return out
def fixtures():
    B=(F(0),F(0));A=(F(6,5),F(0));P=(A,B);Q=tuple((-y,x-F(3,5))for x,y in P)
    def coll(p,q):return max(abs(p[0]-q[0]),abs(p[1]-q[1]))<1
    g=[sum(1<<j for j,p in enumerate(P)if coll(q,p))for q in Q];need(g==[2,2],'fixture graph')
    boxes=[(F(-1,2),F(17,10),F(-11,10),F(11,10)),(F(-1,2),F(17,10),F(-95,100),F(125,100))]
    fits=lambda p,b: b[0]+F(1,2)<=p[0]<=b[1]-F(1,2)and b[2]+F(1,2)<=p[1]<=b[3]-F(1,2)
    for b in boxes:need(all(fits(p,b) for p in P),'source fit')
    oo=[reach(g,sum(1<<i for i,q in enumerate(Q)if not fits(q,b)),3)for b in boxes];need(oo==[{0:3},{}],'closure fixture');need(all(not coll(u,v)for u,v in itertools.combinations([A,*Q],2)),'SAT fixture')
    rr=[dict(id=i,n=3,square_id=i,x=str(float(x)),y=str(float(y)),angle='0')for i,(x,y)in enumerate([A,*Q])]
    out=routes(rr);need(all(a[1]=='ok' for a in out.values()),'fixture v20')
    return dict(graph_rows=g,clone_only_roots=0,positive_closed_roots=oo[0],shifted_box_closed_roots=oo[1],physical_v20=out)
def build(rr):
    # Input positions are exact decimal strings. The admitted source is already wall-centered.
    P=[(I(r['x']),I(r['y']))for r in rr];rot=[(-y,x)for x,y in P]
    AX=[((iv.cos(I(r['angle'])),iv.sin(I(r['angle']))),(-iv.sin(I(r['angle'])),iv.cos(I(r['angle']))))for r in rr]
    half=[sum(abs(z[0])for z in ax)/2 for ax in AX]
    hd=[]
    for p,h in zip(P,half):need(all(abs(v)+h<H for v in p),'fixed source outside')
    for axis in (0,1):
        need(abs(max(float((p[axis]+h).b)for p,h in zip(P,half))+min(float((p[axis]-h).a)for p,h in zip(P,half)))<1e-14,'not centered')
    n=len(rr);N=np.empty((n,n,4,2),dtype=np.int64);bot=np.empty((n,n,4),dtype=np.int64);top=bot.copy();bOut=[];bFloat=[]
    for i,pp in enumerate(rot):
        real=[z for d in (0,1) for z in (-H+half[i]-pp[d],H-half[i]-pp[d])]
        v=[lo(real[0]*G),hi(real[1]*G),lo(real[2]*G),hi(real[3]*G)];bOut.append(v);bFloat.append([float(z.mid)for z in real])
        for j,p in enumerate(P):
            for u,(x,y)in enumerate(AX[i]+AX[j]):
                # Rotated square has exactly its original orientation modulo pi/2.
                r=sum(abs(x*a+y*b)for a,b in AX[i]+AX[j])/2
                off=(pp[0]-p[0])*x+(pp[1]-p[1])*y
                a,b=(int(round(float(z.mid)*S))for z in (x,y));need(abs(S*x-a)<1 and abs(S*y-b)<1,'normal error')
                N[i,j,u]=[a,b];bot[i,j,u]=hi(S*(-r-off))+2*LIM;top[i,j,u]=lo(S*(r-off))-2*LIM
                need(I(int(bot[i,j,u]))>S*(-r-off)+2*LIM and I(int(top[i,j,u]))<S*(r-off)-2*LIM,'inward SAT')
    return N,bot,top,np.array(bOut,dtype=np.int64),np.array(bFloat)
def fmtPose(p):
    # use exact decimal sums; rotation by 90 deg leaves a square's orientation unchanged.
    from decimal import Decimal,localcontext
    with localcontext()as ctx:
        ctx.prec=75;return str(Decimal(p.numerator)/Decimal(p.denominator))
def layout(rr,root,C,tx,ty):
    p=[(F(r['x']),F(r['y']),r['angle'])for r in rr];v=[]
    for i,(x,y,t)in enumerate(p):
        if i==root or not(C>>i)&1:v.append((x,y,t))
        if (C>>i)&1:v.append((-y+tx,x+ty,t))
    return [dict(id=i,n=len(v),square_id=i,x=fmtPose(x),y=fmtPose(y),angle=a)for i,(x,y,a)in enumerate(v)]
def solve(rr):
    fx=fixtures();original=routes(rr);need(original['raw'][1]=='ok','unadmitted raw source')
    N,B,T,WO,WF=build(rr);X,Y=N[...,0],N[...,1];B=B*G;T=T*G
    # Guard for all intermediate products used below.
    need(2*LIM*G*S<2**62 and max(np.max(np.abs(B)),np.max(np.abs(T)))<2**62,'int overflow')
    posX=np.maximum(0,X);negX=np.minimum(0,X);posY=np.maximum(0,Y);negY=np.minimum(0,Y)
    PP=np.array([[float(r['x']),float(r['y'])]for r in rr]);RP=np.column_stack((-PP[:,1],PP[:,0]));ang=np.array([float(r['angle']) for r in rr]);ax=np.stack((np.cos(ang),np.sin(ang)),axis=1);ay=np.column_stack((-ax[:,1],ax[:,0]))
    axes=np.stack(np.broadcast_arrays(ax[:,None,:],ay[:,None,:],ax[None,:,:],ay[None,:,:]),axis=2)
    support=sum(abs(np.sum(axes*z,axis=3))for z in (ax[:,None,None,:],ay[:,None,None,:],ax[None,:,None,:],ay[None,:,None,:]))/2
    off=np.sum(axes*(RP[:,None,:]-PP[None,:,:])[:,:,None,:],axis=3)
    pw=1<<np.arange(37,dtype=np.int64);allmask=(1<<37)-1
    def classify(c,mask,point=False):
        a,b,d,e=c
        # The doubles below are a witness heuristic ONLY; all search pruning uses strict integer tests on closed boxes.
        if point:
            x=(a+b)/(2*G);y=(d+e)/(2*G)
            E=(np.abs(off+axes[:,:,:,0]*x+axes[:,:,:,1]*y)<support-1e-12).all(axis=2)
            bad=(x<WF[:,0]-1e-12)|(x>WF[:,1]+1e-12)|(y<WF[:,2]-1e-12)|(y>WF[:,3]+1e-12)
        else:
            low=posX*a+negX*b+posY*d+negY*e
            high=negX*a+posX*b+negY*d+posY*e
            E=((low>B)&(high<T)).all(axis=2)
            bad=(b<WO[:,0])|(a>WO[:,1])|(e<WO[:,2])|(d>WO[:,3])
        g=(E@pw).tolist();bm=int(bad@pw);d0=reach(g,bm,mask)
        clone=sum(not(g[i] or (bm>>i)&1)for i in d0)
        return d0,clone
    # Defend cube coverage even if some translations correspond to a pivot outside all walls.
    need(np.max(np.abs(WO))<LIM*G,'translation cube not wide enough')
    chk=classify((0,0,0,0),allmask,True)
    start=time.process_time();Q=collections.deque([((-LIM*G,LIM*G,-LIM*G,LIM*G),allmask,0)])
    closed=collections.Counter();live=collections.Counter();tests=0;pointtests=0;hits=0;clonehits=0;best=None;unresolved=[];opaque=0;maxdepth=0
    while Q and tests<40000 and time.process_time()-start<116:
        c,mask,k=Q.popleft();a,b,d,e=c;maxdepth=max(k,maxdepth);tests+=1
        roots,_=classify(c,mask);nr=len(roots)
        if not nr:closed[k]+=1;continue
        live[k]+=1;newmask=sum(1<<i for i in roots);pd0,pc=classify(c,newmask,True);pointtests+=1;hits+=len(pd0);clonehits+=pc
        tx=F(a+b,2*G);ty=F(d+e,2*G)
        for i,C in pd0.items():
            r=layout(rr,i,C,tx,ty);rs=routes(r)
            if all(q[1]=='ok'and F(q[0])<=W for q in rs.values()):
                # Serializer/parser acceptance is checked again by parent before any offer.
                best=dict(root=i,closure=C,tx=str(tx),ty=str(ty),routes=rs,rows=r);break
        if best:break
        if b-a<=1 or e-d<=1:unresolved.append((c,newmask,k));continue
        l=(a+b)//2;m=(d+e)//2
        for aa,bb in ((a,l),(l,b)):
            for dd,ee in ((d,m),(m,e)):Q.append(((aa,bb,dd,ee),newmask,k+1))
    pending=list(Q)+unresolved
    unc=sum(F((b-a)*(e-d),G*G) for (a,b,d,e),_,_ in pending)
    area=sum(F(256*count,4**k)for k,count in closed.items())
    if not best:need(area+unc==256,'tree area')
    diag=dict(closed_cells_by_depth=dict(sorted(closed.items())),expanded_cells_by_depth=dict(sorted(live.items())),pending_cells=len(pending),pending_area=str(unc),pending_anchor_instances=sum(m.bit_count()for _,m,_ in pending),total_area='256',closed_area=str(area),tests=tests,depth=maxdepth,midpoint_tests=pointtests,midpoint_candidate_roots=hits,midpoint_clone_only_roots=clonehits,origin_registration_candidate_roots=len(chk[0]),origin_registration_clone_only=chk[1],physical38=best)
    return dict(fixture=fx,source_raw_and_transports=original,verdict='candidate' if best else ('all_continuous_pivots_excluded_for_this_fixed_mount_and_rotation'if not pending else'inconclusive'),proof=diag)
if __name__=='__main__':
    if sys.argv[1]=='fixture':print(json.dumps(fixtures(),indent=2))
    else:print(json.dumps(solve(ref(Path(sys.argv[1]))),indent=2))

