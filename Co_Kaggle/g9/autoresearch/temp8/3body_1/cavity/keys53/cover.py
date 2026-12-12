"""Conservative whole-box center/angle cover; if two possible centers cannot be 1 apart, stop."""
import os
for q in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[q]='1'
from ctrl import *
import numpy as np
import math,time
G=2**24;Q=10**6;D=7*G//2;PW=np.array([1<<j for j in range(52)],dtype=np.int64);OPT=np.array([1<<j for j in IDS],dtype=np.int64)
def approx(v,d):
    k=int(round(float(v.mid)*d));need(abs(d*v-k)<1,'mid scalar sign enclosure');return k
def floorc(v,d):
    i=math.floor(float(v.a)*d)-1;need(I(i)<=d*v,'invalid lower bound');return i
def ceilc(v,d):
    i=math.ceil(float(v.b)*d)+1;need(I(i)>=d*v,'invalid upper bound');return i
def prep(rr):
    cc=[];xy=[];ang=[]
    for r in rr:
        a=I(r['angle']);cc.append([approx(iv.cos(a),Q),approx(iv.sin(a),Q)]);xy.append([approx(I(r['x']),G),approx(I(r['y']),G)]);ang.append(a)
    return np.array(xy,dtype=np.int64),np.array(cc,dtype=np.int64),ang
def basis(k,ang):
    res=[];wid=iv.pi/(4*k);h=ceilc(wid,Q)
    for j in range(k):
        a=(-1+I(2*j+1)/k)*iv.pi/4;c,s=iv.cos(a),iv.sin(a)
        # Rotation changes any unit normal by <=wid. Combined Minkowski support has derivative in magnitude <=1.
        wall=max(Q//2,floorc((abs(c)+abs(s))/2-wid,Q))
        minh=np.array([max(Q,floorc((1+abs(iv.cos(a-b))+abs(iv.sin(a-b)))/2-wid,Q))*G for b in ang],dtype=np.int64)
        res.append((approx(c,Q),approx(s,Q),h,wall,minh))
    return res
def possible(bits):
    return (bits==0)|np.isin(bits,OPT)
def certify_cells(P,cc,ang,C,R,k):
    basis_vec=basis(k,ang);out=[];disk_any=[];total_zero=0
    for start in range(0,len(C),256):
        c=C[start:start+256];xx=c[:,0,None];yy=c[:,1,None]
        dx=xx-P[None,:,0];dy=yy-P[None,:,1];a,b=cc[:,0],cc[:,1]
        # coordinate magnitudes <3.5 on both sides. Integer approximation error in dot*QG < 24G+4Q+2R.
        # Covers normal coeffs rounding <1/Q, source center rounding <1/G, and support-radius normal rounding.
        err=24*G+4*Q+2*R
        s1=abs(dx*a+dy*b)+R*(abs(a)+abs(b))+err;s2=abs(-dx*b+dy*a)+R*(abs(a)+abs(b))+err
        du=np.maximum(0,(s1+G-1)//G-Q//2);dv=np.maximum(0,(s2+G-1)//G-Q//2)
        dmask=(du*du+dv*dv<(Q//2)**2)@PW
        wall=(np.maximum(abs(c[:,0]),abs(c[:,1]))-R)*100+50*G>389*G
        ds=possible(dmask)&~wall;disk_any.append(ds)
        allowed=np.zeros((len(c),9),dtype=bool)
        if ds.any():
            dx,dy,s1,s2,dmask=dx[ds],dy[ds],s1[ds],s2[ds],dmask[ds];cx=c[ds];tags=np.zeros((len(cx),9),dtype=bool);zero=np.zeros(len(cx),dtype=bool)
            for x,y,rad,wh,tl in basis_vec:
                # The L1 upper bound on |D| controls bearing rotation. sqrt2*R<2R.
                er=err+rad*(abs(dx)+abs(dy)+2*R)
                m1=abs(x*dx+y*dy)+(abs(x)+abs(y))*R+er
                m2=abs(-y*dx+x*dy)+(abs(x)+abs(y))*R+er
                E=(s1<tl)&(s2<tl)&(m1<tl)&(m2<tl)
                mask=dmask|(E@PW);wv=(np.maximum(abs(cx[:,0]),abs(cx[:,1]))-R)*Q+wh*G<=389*(Q//100)*G
                zero|=(mask==0)&wv
                tags|=((mask[:,None]==0)|(mask[:,None]==OPT[None,:]))&wv[:,None]
            allowed[ds]=tags;total_zero+=int(zero.sum())
        out.append(allowed)
    return np.concatenate(out),np.concatenate(disk_any),total_zero
def hull(points):
    ps=sorted(set(points))
    if len(ps)<=2:return ps
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    def half(seq):
        h=[]
        for r in seq:
            while len(h)>1 and cross(h[-2],h[-1],r)<=0:h.pop()
            h.append(r)
        return h
    return half(ps)[:-1]+half(ps[::-1])[:-1]
def diameter(c,R):
    h=hull([(int(x)+dx,int(y)+dy) for x,y in c for dx in(-R,R)for dy in(-R,R)])
    z=max(((a[0]-b[0])**2+(a[1]-b[1])**2 for a,b in itertools.combinations(h,2)),default=0)
    return z,len(h)
def solve(rr):
    P,cc,ang=prep(rr);start=time.process_time()
    need(np.max(np.abs(P))<D and 30*Q*G<2**62 and 20*Q*20*Q<2**62,'int64 budget')
    C=np.array([[0,0]],dtype=np.int64);R=D;hist=[];active=IDS[:];upper={};possible_ids=IDS[:]
    for depth,k in enumerate([8,8,8,8,8,16,24,32,48,64,96],1):
        if time.process_time()-start>108:break
        R//=2;C=np.concatenate([C+np.array((x,y))for x in(-R,R)for y in(-R,R)])
        flags,df,z=certify_cells(P,cc,ang,C,R,k)
        ds={};npending=[]
        for sid in IDS:
            f=flags[:,IDS.index(sid)]
            # If already excluded previously, its coarse upper remains valid.
            if sid not in possible_ids:continue
            u,l=diameter(C[f],R);ds[sid]=dict(possible_center_cells=int(f.sum()),hull_vertices=l,squared_diameter_numerator=u,upper_diameter=math.sqrt(u)/G,closed=u<G*G);upper[sid]=ds[sid]
            if u>=G*G:npending.append(sid)
        hist.append(dict(depth=depth,closed_cell_side=str(F(2*R,G)),bearings=k,all_processed_cells=len(C),disk_only_cells=int(df.sum()),full_host_cells_still_unexcluded=z,by_deletion=ds))
        possible_ids=npending
        if not possible_ids:break
        C=C[np.any(flags[:,[IDS.index(i)for i in possible_ids]],axis=1)]
        if len(C)==0:break
    return dict(preflight='all_nine_closed'if not possible_ids else'not_excluded',box='[-3.89,3.89]^2',coordinate_grid=G,normal_grid=Q,diameter_denominator=G*G,verified_n52_source_sha='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',chosen_deletion=max(possible_ids,key=lambda i:(upper[i]['squared_diameter_numerator'],-i))if possible_ids else None,possible_ids=possible_ids,last_bounds=upper,levels=hist)
if __name__=='__main__':print(json.dumps(solve(source(sys.argv[1])),indent=2))

