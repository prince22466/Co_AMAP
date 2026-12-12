"""Conservative recyclable-void material budget for connected releases, n90/89."""
from __future__ import annotations
import argparse, csv, hashlib, io, itertools, json, math, subprocess
from collections import defaultdict, Counter
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from autoresearch.common.geometry import groups,save_candidates
from autoresearch.common.score_official import verify
from ..ultra_318.strike import verts, hv, sat_pairs, V20
from .clique import cap as disk_clique

PIN='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
U=Q=10**6
DON=999995
HERE=Path(__file__).parent

def wn(t):
    return Q*Q-t*t,2*Q*t,Q*Q+t*t

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def add4(path,rows):
    n=len(rows)
    pd.DataFrame([[f'{n:03d}_{i}','%s'%r[0],'%s'%r[1],'%s'%r[2]] for i,r in enumerate(rows)],
                 columns=['id','x','y','angle']).to_csv(path,index=False)
    direct=[tuple(map(str,r)) for r in rows]
    R={'decimal':direct,'python':[[repr(float(x)) for x in r] for r in direct]}
    for mode in (None,'round_trip'):
        s=pd.read_csv(path,float_precision=mode).to_csv(index=False)
        R['pandas_'+str(mode)] = list(map(tuple,pd.read_csv(io.StringIO(s),dtype=str)[['x','y','angle']].to_numpy()))
    valid={k:verify((n,r)) for k,r in R.items()}
    assert all(v[2] is not None for v in valid.values()),valid
    return dict(n=n,file=path.name,sha=sha(path),routes=valid,max_side=max(float(v[2]) for v in valid.values()))

def row9():
    eps=F(1,10000000)
    D=[(.5000001+i*(1+1e-7),.5000001+j*(1+1e-7),0.) for j in (1,2) for i in range(3)]
    before=np.array(D+[(1-.5e-7,.5000001,0.),(2+.5e-7,.5000001,0.)])
    after=np.array(D+[(.5000001+i*(1+1e-7),.5000001,0.) for i in range(3)])
    return before,after

def exact_t(t,x):
    # Rational proof of approximation between decimal-radian raw pose and
    # nearby exact rational rotation. The sin/cos alternating series decrease
    # monotonically for |x|<=1. Range checked for all owned/calibration data.
    x=F(x)
    assert abs(x)<=1
    su=F(0);cu=F(0)
    for k in range(12):
        su+=(-1)**k*x**(2*k+1)/math.factorial(2*k+1)
        cu+=(-1)**k*x**(2*k)/math.factorial(2*k)
    es=abs(x)**25/math.factorial(25)
    ec=abs(x)**24/math.factorial(24)
    a,b,d=wn(t)
    err=max(abs(su-F(b,d))+es,abs(cu-F(a,d))+ec)
    assert err<F(1001,10**9),(x,t,float(err))
    return err

def shift(x,r):return x<<r if r>=0 else x>>(-r)

def fullspan(x,delta):
    if delta<=0:return x
    v=1
    while v<delta+1:
        s=min(v,delta+1-v);x|=(x<<s);v+=s
    return x

def expand(x,rows,stride):
    d={}
    y=0
    for j,lo,hi in rows:
        k=hi-lo
        if k not in d:d[k]=fullspan(x,k)
        y |= shift(d[k],j*stride+lo)
    return y

def circle(step):
    # Roll-corrected center+pixel half-diagonal sum < 1.415*step.
    # .707107 is itself larger than sqrt(.5). All integer squares.
    rr=707107 + (1415*step+999)//1000
    j=rr//step
    return [(v,-(m:=math.isqrt(rr*rr-(v*step)**2)//step),m) for v in range(-j,j+1)]

def square(step,arc):
    t,side,dr=arc
    a,b,d=wn(t)
    # A true vertex moves < .708*dr per axis at angular distance dr.
    # Both original-area cell and potential-center cell together have
    # whole coordinate halfwidth step, not step/2 each now.
    slack=(708*dr+999)//1000+step
    # For p center in a footprint pixel, require candidate's relaxed SAT
    # scope including position+physical square variation in donor frame.
    M=math.ceil((707107+slack)/step)
    R=[]
    for y in range(-M,M+1):
        possible=[]
        for x in range(-M,M+1):
            if all(2*abs(j*x*step+k*y*step)<=d*U+2*slack*(abs(j)+abs(k)) for j,k in ((a,b),(-b,a))):
                possible.append(x)
        if possible:R.append((y,min(possible),max(possible)))
    return R

def many(m):
    while m:b=m&-m;yield b;m-=b

def index(m):return m.bit_length()-1

def cluster_layers(adj,K):
    old={1<<i for i in range(len(adj))}
    yield 0,{0}
    for k in range(1,K+1):
        yield k,old
        if k==K:break
        nex=set()
        for S in old:
            neighborhood=0
            for b in many(S):neighborhood|=adj[index(b)]
            nex.update(S|b for b in many(neighborhood&~S))
        old=nex

def active_subs(S,masks):
    t=S
    while True:
        if t in masks:yield t
        if not t:break
        t=(t-1)&S

def to_parts(S):return [index(x) for x in many(S)]

def centers_list(bits,ss,offset):
    return [(index(i)%ss-offset,index(i)//ss-offset) for i in many(bits)]

def xymat(pts):
    if not pts:return None
    return np.array(pts,np.int32)

def gridcover(points,step):
    if points is None:return 0
    # A block of n x n original closed cells has diagonal <1.
    s=math.isqrt((U*U-1)//(2*step*step))
    best=10**9
    for y in (0,s//3,2*s//3):
        for x in (0,s//3,2*s//3):
            cells=(points+np.array((x,y)))//s
            best=min(best,np.unique(cells[:,0]+2048*cells[:,1]).size)
    return int(best)


def clip(poly,axis,c,sign):
    if not poly:return []
    q=poly[-1]; g=sign*(q[axis]-c); out=[]
    for p in poly:
        h=sign*(p[axis]-c)
        if (g<0)!=(h<0):
            t=g/(g-h);out.append(tuple(v+t*(w-v) for v,w in zip(q,p)))
        if h>=0:out.append(p)
        q,g=p,h
    return out

def polyarea(poly):
    if len(poly)<3:return F(0)
    return abs(sum(q[0]*p[1]-q[1]*p[0] for q,p in zip(poly,poly[1:]+poly[:1])))/2

def exact_gap(gap,signed,box,origin,step,G,ss,offset):
    usq=U*U
    scale=10**8
    maskcells={xy for xy in centers_list(gap,ss,offset)}
    def cell(x,y):
        a,b=origin+x*step,origin+y*step
        return (max(a,box[0]),min(a+step,box[1]),max(b,box[0]),min(b+step,box[1]))
    area={(x,y):F((hi-lo)*(up-dn)) for x,y in maskcells for lo,hi,dn,up in [cell(x,y)]}
    for x,y,t in signed:
        a,b,d=wn(t)
        P=[(F(x)+F(DON*(i*a-j*b),2*d),F(y)+F(DON*(i*b+j*a),2*d))
             for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]]
        for i in range(math.floor((min(q[0] for q in P)-origin)/step),
                       math.ceil((max(q[0] for q in P)-origin)/step)):
            x0,x1,_,_=cell(i,0)
            pp=clip(clip(P,0,x0,1),0,x1,-1)
            if not pp:continue
            for j in range(math.floor((min(q[1] for q in pp)-origin)/step),
                           math.ceil((max(q[1] for q in pp)-origin)/step)):
                if (i,j) not in area:continue
                _,_,y0,y1=cell(0,j)
                R=clip(clip(pp,1,y0,1),1,y1,-1)
                area[i,j]-=polyarea(R)
    w=[];spatial=defaultdict(int);density=np.zeros((G,G),int)
    for (x,y),a in area.items():
        assert a>=0,((x,y),a)
        Wa=math.ceil(a*scale/usq)
        if Wa==0:gap&=~(1<<((y+offset)*ss+x+offset));continue
        pos=1<<((y+offset)*ss+x+offset)
        while len(w)<Wa.bit_length():w.append(0)
        for t in many(Wa):w[index(t)]|=pos
        spatial[str((x*4//G,y*4//G))]+=Wa
        density[y,x]=Wa
    def weight(R):return sum((R&m).bit_count()<<i for i,m in enumerate(w))
    # Exact upper since independent ceilings sum; geometrical sanity from
    # union of disjoint rational interior squares (slightly conservatively clipped).
    return gap,weight,scale,dict(sorted((s,v/scale) for s,v in spatial.items())),density

def evaluate(P,signed,path,K,step,box,arcs,origin,detail=False,max_mis=0,target=None,weighting=False,allpairs=False,radial3=False,from_atlas=None):
    G=(box[1]-origin+step-1)//step
    circle_spec=circle(step);block_pad=max(max(abs(i) for i in a) for a in circle_spec)+5
    ss=G+2*block_pad
    def ix(x,y):return (y+block_pad)*ss+x+block_pad
    with path.open('w') as f:
        print(len(P),len(arcs),K,G,90,int(detail),step,origin,*box,file=f)
        for t in signed:print(*t,file=f)
        for t,s,e in arcs:print(t,s,file=f)
    bymask=defaultdict(int);byangle=defaultdict(int);gap=0
    if from_atlas is not None:
        assert path.read_text()==from_atlas.read_text(),(path,from_atlas)
        log=from_atlas.with_suffix('.log').read_text()
        stream=from_atlas.with_suffix('.txt').open()
    else:
        time=subprocess.run([str(path.parent/'atlas')],input=path.read_text(),capture_output=True,check=True,text=True)
        log=time.stderr
        (path.with_suffix('.log')).write_text(log)
        (path.with_suffix('.txt')).write_text(time.stdout)
        stream=path.with_suffix('.txt').open()
    for row in stream:
        p=row.split()
        x,y=map(int,p[1:3])
        # OR, not XOR; options may share same position.
        bit=1<<ix(x,y)
        if p[0]=='g':gap|=bit;continue
        hi,low=map(int,p[-2:])
        mask=(hi<<64)|low
        if p[0]=='p':bymask[mask]|=bit
        else:byangle[(int(p[3]),mask)] |= bit
    stream.close()
    if weighting:
        gap,weight,scale,spatial,density=exact_gap(gap,signed,box,origin,step,G,ss,block_pad)
        np.savez_compressed(path.with_suffix(".npz"),density=density,origin=origin/U,step=step/U,box=np.asarray(box)/U)
    else:
        scale=U*U
        weight=lambda r:r.bit_count()*step*step
        spatial=None
    near=cKDTree(P[:,:2]).query_pairs(1.50,output_type='ndarray')
    near=near[sat_pairs(P,P,*near.T)<.065].tolist()
    adj=[0]*len(P)
    for i,j in near:
        adj[i]|=1<<j;adj[j]|=1<<i
    reach={m:expand(bits,circle_spec,ss)&gap for m,bits in bymask.items()}
    rangle=defaultdict(int)
    if detail:
        specifications=[square(step,t) for t in arcs]
        for (t,mask),bits in byangle.items():rangle[mask]|=expand(bits,specifications[t],ss)&gap
    layer=[]
    print(path.stem, log.strip(),len(bymask),len(byangle),flush=True)
    def val(S,ref):
        C=0;R=0
        for t in active_subs(S,ref):R|=ref[t]
        A=weight(R)
        return A,R
    if radial3:
        assert K>=3
        R=[0]*len(signed)
        radial=[]
        for i,j in itertools.combinations(range(len(signed)),2):
            ds=[max(0,abs(signed[i][c]-signed[j][c])-2) for c in (0,1)]
            if sum(d*d for d in ds)<8*U*U:
                radial.append((i,j));R[i]|=1<<j;R[j]|=1<<i
        plan=((k,states) for k,states in cluster_layers(R,3) if k==3)
    elif allpairs:
        assert K>=2
        plan=((k,set(sum(1<<j for j in c) for c in itertools.combinations(range(len(P)),k))) for k in range(3))
    else: plan=cluster_layers(adj,K)
    for k,states in plan:
        counts=[0,0,0,0,0]
        best=[];survivors=[];branches=[]
        checked=0
        max_area=0
        for S in sorted(states):
            checked+=1
            A,R=val(S,reach)
            if detail:
                A2,R2=val(S,rangle)
                A,R=min((A,R),(A2,R2))
            if A>max_area:max_area=A
            # Potential entrants can occupy only k by old donor area.
            area=k+A//scale
            entry=dict(ids=to_parts(S),reachable_gap_area=A/scale,warning='bounds not physical')
            if target is None:need=k+1
            else:need=target-len(P)+k
            if area<need:counts[0]+=1;reason='area'
            else:
                pts=0
                for m in active_subs(S,bymask):pts|=bymask[m]
                xy=centers_list(pts,ss,block_pad)
                approx=gridcover(xymat(xy),step)
                entry['centroid_cells']=len(xy)
                entry['gridcover']=approx
                if approx<need:counts[1]+=1;reason='gridcover'
                else:
                    if max_mis:
                        zz=disk_clique(xymat(xy),step,need,nlimit=max_mis)
                        entry['disk_clique']=zz
                        if zz['closed']:counts[2]+=1;reason='disk'
                        else:survivors.append((entry,S,pts));reason='open'
                    else:survivors.append((entry,S,pts));reason='open'
            if allpairs and k==2:branches.append(dict(ids=to_parts(S),certificate=reason,area_weight=A))
            if len(best)<15 or A/scale>best[-1][0]:
                best.append((A/scale,S,entry))
                best=sorted(best,key=lambda q:(-q[0],q[1]))[:15]
        row=dict(k=k,states=len(states),area_closed=counts[0],gridcover_closed=counts[1],disk_clique_closed=counts[2],survivors=len(survivors),
                 max_area=max_area/scale,best=[e for _,S,e in best],
                 open_ids=[e['ids'] for e,_,_ in survivors] if k<=3 else None,
                 top_open=sorted((e for e,_,_ in survivors),key=lambda q:(-q['reachable_gap_area'],q['ids']))[:25],
                 all_open=sorted((e for e,_,_ in survivors),key=lambda q:(-q['reachable_gap_area'],q['ids'])) if k<=5 else None,branches=branches if allpairs and k==2 else None)
        layer.append(row)
        print(path.stem,row['k'],row['states'],row['area_closed'],row['gridcover_closed'],row['survivors'],row['max_area'],flush=True)
    return dict(step=step/U,wall_envelope=[x/U for x in box],arc_count=len(arcs),
                gap_upper_area=weight(gap)/scale,spatial_gap_area=spatial,signed_graph=near,
                log=log.strip(),allpairs=allpairs,radial3=radial if radial3 else None,layers=layer)

def bins(m):
    p=[round(-415000+830000*i/m) for i in range(m+1)]
    arr=[]
    for a,b in zip(p,p[1:]):
        c=(a+b)//2
        e=2*max(c-a,b-c)
        arr.append((c,U-e-2,e))
    return arr

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path)
    a.add_argument('--baseline',type=Path,default=(Path('submissions/submission_13.csv') if Path('submissions/submission_13.csv').exists() else Path('submission_13.csv')));a.add_argument('--notebook',type=Path,default=Path('autoresearch/common/official_v20.ipynb'))
    a.add_argument('--step',type=int,default=40000);a.add_argument('--bins',type=int,default=32)
    a.add_argument('--k',type=int,default=6);a.add_argument('--detail',action='store_true');a.add_argument('--weight',action='store_true')
    a.add_argument('--n89-strict',action='store_true');a.add_argument('--radial3',action='store_true');a.add_argument('--allpairs',action='store_true');a.add_argument('--reuse',type=Path);a.add_argument('--clique',type=int,default=0);a.add_argument('--case',choices=('all','control','n90','n89'),default='all')
    z=a.parse_args(); O=z.out.resolve();O.mkdir(exist_ok=True,parents=True)
    F0=z.baseline
    assert sha(F0)==PIN and sha(z.notebook)==V20
    D={n:r for n,r in groups(F0) if n in [88,89,90]}
    subprocess.run(['g++','-O3','-std=c++17',str(HERE/'atlas.cpp'),'-o',str(O/'atlas')],check=True)
    result=dict(baseline=PIN,v20=V20,cases=[])
    if z.case in ('all','control'):
        P,after=row9()
        w0=add4(O/'control_before.csv',P)
        w1=add4(O/'control_after.csv',after)
        s=[[int(round(x*U)),int(round(y*U)),0] for x,y,t in P]
        c=evaluate(P,s,O/'planted.in',2,z.step,(0,3000008),bins(z.bins),0,z.detail,target=9,weighting=z.weight,max_mis=z.clique)
        result['cases'].append(dict(n=8,target=9,source=w0,positive=w1,geometry=c))
    for n,target,L in ((90,91,10000000),(89,91,10000000) if z.n89_strict else (89,92,9980000)):
        if z.case not in ('all',f'n{n}'):continue
        raw=D[n]; p=np.asarray(raw,float)
        source=add4(O/f'source_{n}.csv',raw)
        # One exact rational origin shift which keeps quantization errors
        # ≤ 1/2 micro-unit. Existing n90 already centered. n89 common shift
        # 0.474874 from official bbox center, under 3e-7 offset.
        origin_shift=0 if n==90 else 474874
        p[:,:2]-=origin_shift/U
        s=[];outer=[]
        for (x,y,t),r in zip(p,raw):
            t0=round(Q*math.tan(t/2))
            e=exact_t(t0,r[2])
            xc,yc=round(U*x),round(U*y)
            for x1,x2 in zip((xc,yc),r[:2]):assert abs(F(x1+origin_shift,U)-F(x2))<=F(501,10**9)
            # Every point of rational nominal DON square lies in true
            # source square. Coordinate error ≤.501e-6 each; max per
            # normal is ≤1.002e-6. Column rotational error <=2.002e-6
            # in 1-norm, adds ≤1.001e-6 support.
            s.append([xc,yc,t0])
            aa,bb,dd=wn(t0); half=F(DON*(abs(aa)+abs(bb)),2*dd)
            outer.append([F(xc)-half,F(xc)+half,F(yc)-half,F(yc)+half])
        lo=max(0,z.k); bounds=[]
        for axis in (0,1):
            a=sorted(r[axis*2] for r in outer)[lo]
            b=sorted((r[axis*2+1] for r in outer),reverse=True)[lo]
            # Real box [-L/2,L/2] shifted into donor coords: left ≤ a,
            # right ≥ b. So common center is in [b-L/2, a+L/2].
            bounds.append((b-F(L,2),a+F(L,2)))
        assert all(a<=b for a,b in bounds)
        # Isotropic wall superbox; using separate axes would only tighten.
        bds=[math.floor(min(a for a,b in bounds)-F(L,2))-1,math.ceil(max(b for a,b in bounds)+F(L,2))+1]
        atlas_origin=(bds[0]//z.step)*z.step
        g=evaluate(p,s,O/f'n{n}.in',z.k,z.step,bds,bins(z.bins),atlas_origin,z.detail,target=target,weighting=z.weight,max_mis=z.clique,allpairs=z.allpairs,radial3=z.radial3,from_atlas=None if not z.reuse else z.reuse/f'n{n}.in')
        stretch_guard={}
        if n==90:
            R=9980000
            for band,(a,b) in enumerate(bounds):stretch_guard[band]=float((a+L-b)/U)
            assert all(lo0>9.98 for lo0 in stretch_guard.values())
        result['cases'].append(dict(n=n,target=target,physical_width=L/U,source=source,
               translation_bounds=[(float(a/U),float(b/U)) for a,b in bounds],
               n90_stretch_min_span=stretch_guard,geometry=g))
    (O/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
