"""Finite two-donor rectangular modules and generic non-slicing five-box geometry."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product,combinations
from pathlib import Path
import heapq,math,subprocess,tempfile
import numpy as np
from autoresearch.common.geometry import groups,bounds,grid_side
from autoresearch.common.score_official import load_sides
from autoresearch.temp8.dotty_1.interior_excision.cut import SOURCE,SIDES,inp,crop_phases,crop_best,ids
from autoresearch.temp8.dotty_1.n115_material_transport.transport import exact,gaps,wrap
from autoresearch.temp8.dotty_1.n86_cavity.cavity import save,sha
ROOT=Path(__file__).parent
K=10**7
G=12
HALF=2e-7
DD=(37,41,52,55,69,76,83,87,104,109,122,128,148,171,178,182,197,202,234,237,263,299,412,505,871)
EX={38,82,84,86,91,92,101,115,155,156,161,175,190,212,219,242,271,274,318}
WSET=sorted(set([v-f for v in range(8,31)for f in (.24,.02)]+[22.995,29.995]))
LOSS_MIN=2e-6
KEEP=64
NSEQ=18

def f(x):return x/K
def greed(space):return max(0,(space-G)//K)
def nextgrid(v):return (v+K-G-1)//K*K+G
def grid(a,b):
    return dict(src=0,n=a*b,w=a*K+G,h=b*K+G,grid=(a,b),ids=[])
def module(Q,n,I):
    v,sp=inp(Q)
    tilt=int(np.count_nonzero(abs(wrap(v[:,2]))>.085))
    V=dict(src=n,n=len(v),w=math.ceil(sp[0]*K)+G,h=math.ceil(sp[1]*K)+G,ids=I.tolist(),
           tilt=tilt,true_W=float(sp[0]),true_H=float(sp[1]))
    V['excess']=len(v)-greed(V['w'])*greed(V['h'])
    denom=max(1e-8,sp[0]*sp[1]);V['density']=len(v)/denom
    return V
def harvest(t):
    n,X=t;p,sp=inp(X)
    Q={}
    A=(.30,.46,.64,.82,1.00001)
    B=(.21,.33,.47,.65,.82)
    W=set(product(A,B))|set(product(B,A))
    C=0;searches=0
    for a,b in sorted(W):
        w,h=float(sp[0]*a-HALF),float(sp[1]*b-HALF)
        F,f0=crop_phases(p,0,sp[0],w)
        I,i0=crop_phases(p,1,sp[1],h)
        z,it=crop_best(F,I)
        C+=len(F)*len(I);searches+=it
        if not z:continue
        L=ids(z[2],len(p))
        if len(L)<5:continue
        E=module(p[L],n,L)
        if E['tilt']<2 or E['excess']<=0:continue
        Q[tuple(L)]=E
    E=module(p,n,np.arange(len(p)))
    if E['tilt']>=2 and E['excess']>0:Q[tuple(range(n))]=E
    A=list(Q.values())
    def leq(v,w):
        return v['n']>=w['n']and min(v['w'],v['h'])<=min(w['w'],w['h']) and max(v['w'],v['h'])<=max(w['w'],w['h'])
    R=[v for i,v in enumerate(A)if not any(leq(w,v)and(not leq(v,w)or j<i)for j,w in enumerate(A)if i!=j)]
    return dict(source=n,rectangular_ceiling_cases=len(W),raw_paired_cells=C,inspected_paired_cells=searches,
                meaningful_raw=len(A),module_front_count=len(R)),R
def prune(s):
    K={}
    for m in s:K.setdefault(m['src'],[]).append(m)
    def value(r):return (r['excess']+3*r['density']+math.log(r['n'])*.60,r['n'],-(r['w']*r['h']))
    R=[]
    for a in K.values():R.append(max(a,key=value))
    Z={(m['n'], round(min(m['w'],m['h'])/20000), round(max(m['w'],m['h'])/20000))for m in R}
    for v in sorted(s,key=value,reverse=True):
        z=(v['n'],round(min(v['w'],v['h'])/20000),round(max(v['w'],v['h'])/20000))
        if z in Z:continue
        Z.add(z);R.append(v)
        if len(R)>=KEEP:break
    for i,r in enumerate(R):r['id']=i
    return R
def area(ms):return sum(m['w']*m['h']for m in ms)/K**2
def wt(m,r):return (m['h'],m['w'])if r else (m['w'],m['h'])
def extend_grid(V,n,w,h,x,y):
    a=greed(w);b=greed(h)
    if a>0 and b>0:V.append((grid(a,b),0,x,y));return n+a*b
    return n
def one(M,W):
    O=None
    for a,r in product(M,range(2)):
        w,h=wt(a,r)
        if max(w,h)>W:continue
        for c in sorted({w,nextgrid(w)}):
            if c>W:continue
            n=a['n'];V=[(a,r,0,0)]
            n=extend_grid(V,n,c,W-h,0,h)
            n=extend_grid(V,n,W-c,W,c,0)
            s=span(V)
            if O is None or (n,-s)>O[0]:O=((n,-s),V)
    return O
def span(V):
    return max(max(x+wt(m,r)[0]for m,r,x,y in V),max(y+wt(m,r)[1]for m,r,x,y in V))
def fast_slices(M,W):
    heap=[];I=0;best=None;c5=0;ani_best=None;ani_tested=0
    for a,b in combinations(M,2):
        if a['src']==b['src']:continue
        for r,s in product(range(2),repeat=2):
            aw,ah=wt(a,r);bw,bh=wt(b,s)
            if max(ah,bh)>W or aw+bw>W:continue
            for ca,cb in product(sorted({aw,nextgrid(aw)}),sorted({bw,nextgrid(bw)})):
                cw=ca+cb
                if cw>W:continue
                n=a['n']+b['n']
                V=[(a,r,0,0),(b,s,ca,0)]
                n=extend_grid(V,n,ca,W-ah,0,ah)
                n=extend_grid(V,n,cb,W-bh,ca,bh)
                n=extend_grid(V,n,W-cw,W,cw,0)
                S=span(V);I+=1
                obj=(n,-S)
                ani=max(abs(a['w']-a['h']),abs(b['w']-b['h']))>=K//20
                if ani and n not in EX:
                    ani_tested+=1
                    if ani_best is None or obj>ani_best[0]:ani_best=(obj,V)
                if n not in EX and (best is None or obj>best[0]):best=(obj,V)
                if len(V)==5 and n not in EX and len({tuple(sorted(wt(m,0)))for m,*_ in V})>=4:
                    c5+=1
                    h=(obj,I,V)
                    if len(heap)<14:heapq.heappush(heap,h)
                    elif h[:2]>heap[0][:2]:heapq.heapreplace(heap,h)
    return best,[v for o,i,v in sorted(heap,reverse=True)],dict(mixed_slicing_placements=I,five_box_placements=c5,anisotropic_placements=ani_tested),ani_best
def exact_slicing(ms):
    C={1<<i:[(m['w'],m['h'],[(m,0,0,0)]),(m['h'],m['w'],[(m,1,0,0)])]for i,m in enumerate(ms)}
    L=(1<<len(ms))-1
    for t in range(1,L+1):
        if t in C:continue
        A={};x=(t-1)&t
        while x:
            y=t^x
            if x<y:
                for a,b,V in C[x]:
                    for c,d,W in C[y]:
                        for k in (0,1):
                            v=(a+c,max(b,d))if k==0 else (max(a,c),b+d)
                            if v not in A:
                                W0=[(m,r,z+(a if k==0 else 0),q+(b if k==1 else 0))for m,r,z,q in W]
                                A[v]=V+W0
            x=(x-1)&t
        R=[];H=10**14
        for (w,h),V in sorted(A.items()):
            if h<H:R.append((w,h,V));H=h
        C[t]=R
    return min(C[L],key=lambda v:(max(v[:2]),abs(v[0]-v[1]),v[0]))
def nonslicing(ms):
    D=' '.join(str(t)for V in ms for m in V for t in (m['w'],m['h']))
    seq=f'{len(ms)}\n'+D+'\n'
    with tempfile.TemporaryDirectory()as dir:
        b=Path(dir)/'orderpairs'
        subprocess.run(('c++','-std=c++17','-O3',str(ROOT/'sequence.cpp'),'-o',str(b)),check=True)
        s=subprocess.run([str(b)],input=seq,text=True,capture_output=True,check=True)
    return [[int(q)for q in row.split()]for row in s.stdout.splitlines()]
def quarter(Q):
    q=Q.copy();q[:,:2]=np.c_[-Q[:,1],Q[:,0]];q[:,2]+=np.pi/2
    return inp(q)[0]
def blocks(V):
    return [dict(src=m['src'],n=m['n'],module_id=m.get('id'),raw_ids=m['ids'],grid=m.get('grid'),rot=r,x=f(x),y=f(y),
                 w=f(wt(m,r)[0]),h=f(wt(m,r)[1]))for m,r,x,y in V]
def physical(V,R,D,name):
    Q=[]
    for m,r,x,y in V:
        if m['src']==0:
            a,b=m['grid']
            Q0=np.array([[.5000001+(1+2e-8)*i,.5000001+(1+2e-8)*j,0.]
                         for i,j in product(range(a),range(b))])
        else:Q0=inp(R[m['src']][m['ids']])[0]+[3e-7,3e-7,0.]
        if r:Q0=quarter(Q0)+[3e-7,3e-7,0.]
        Q0[:,:2]+=[f(x),f(y)]
        bb=bounds(Q0);w,h=wt(m,r)
        assert bb[0]>=f(x)-6e-10 and bb[1]>=f(y)-6e-10 and bb[2]<=f(x+w)+6e-9 and bb[3]<=f(y+h)+6e-9
        Q.append(Q0)
    A=np.concatenate(Q)
    e,g=gaps(A)
    assert np.max(g,initial=0.)<=8e-9
    v=exact(A,f(span(V))+2e-6,D,name)
    assert v['side'] and v['side']<=f(span(V))+3e-6
    v['supported_width']=f(span(V));v['explicit_modules']=blocks(V)
    return v
def family_key(V):
    return tuple(sorted((m['src'],m.get('id',-1),m['n'],min(m['w'],m['h']),max(m['w'],m['h']))for m,*_ in V))
def fallback(n,B,S):
    return n not in EX and B[n]-S>LOSS_MIN
def evalr(V,B):
    n=sum(m['n']for m,*_ in V);s=f(span(V))
    return dict(n=n,box_side=s,S13=B[n],width_improvement=B[n]-s,conditional_gain=(B[n]-s)/math.sqrt(n),blocks=blocks(V))
def projection(entries,B):
    C={}
    for e in entries:
        n,L=e['n'],e['side'];a=math.floor(L)
        for t in range(int(33-L)):
            k=min(n+t*(2*a+t),1000);w=L+t+(2e-6 if t else 0.)
            for m in range(max(1,k-2),k+1):
                if m in EX or w<math.sqrt(m)-1e-9:continue
                g=(B[m]-w)/math.sqrt(m)
                if g>0:C[m]=max(C.get(m,0.),g)
    return dict(distinct_count=len(C),saving=math.fsum(C.values()),descendants_not_realized_by_this_script=True)
def main():
    a=ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("widths",type=Path);a.add_argument("out",type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    assert sha(z.baseline)==SOURCE and sha(z.widths)==SIDES
    B={n:float(v)if v else grid_side(n)for n,v in load_sides(z.widths).items()}
    assert abs(sum(B[i]/math.sqrt(i)-1. for i in B)-22.077132078057012)<1e-10
    R={n:np.asarray(raw,float)for n,raw in groups(z.baseline)if n in DD}
    assert set(DD)-set(R)=={76}, sorted(set(DD)-set(R))
    M=[];counts=[]
    with ProcessPoolExecutor(max_workers=2)as proc:
        for c,p in proc.map(harvest,R.items(),chunksize=2):
            counts.append(c);M.extend(p)
    M=prune(M)
    widths=[];schedule=[];verify=[];geometric=[];special=[]
    for v in WSET:
        W=round(v*K);q=one(M,W);g=grid(greed(W),greed(W))
        r,A,c,AB=fast_slices(M,W)
        if r is None:continue
        ((n,s),V)=r;gr=g['n']
        incumbent=max((m for m,L in B.items()if m not in EX and L<=v+1e-12),default=0)
        row=dict(wall=v,grid_n=gr,one_module_n=q[0][0]if q else 0,mixed=evalr(V,B),
                 largest_S13_at_wall=incumbent,shortfall_to_one_gain=incumbent+1-n,
                 requires_one_actual_nonsquare=evalr(AB[1],B) if AB else None,**c)
        for Z in A:
            m=sum(t['n']for t,*_ in Z)
            bound=math.sqrt(sum((t['true_W']*t['true_H']-1e-9)if t['src'] else t['n'] for t,*_ in Z))
            val=B[m]-bound
            schedule.append(dict(width=v,dest=m,area_lb=bound,optimistic_headroom=val,layout=Z,key=family_key(Z)))
        if fallback(n,B,-s/K):
            verify.append((f'mixed_{n}_width{v}',V))
        widths.append(row);geometric.append((row,V,q,g))
        if AB:special.append((row,AB[1]))
    # Pick only area-plausible dimension tuples, add synthetic asymmetry control regardless of physical headroom.
    S=[];ids=set();bucket=set()
    K0=sorted(schedule,key=lambda a:(a['optimistic_headroom'],a['dest'],a['width']),reverse=True)
    for k in K0:
        if k['dest'] in EX or k['optimistic_headroom']<=LOSS_MIN or k['key']in ids:continue
        s=math.floor(k['width'])
        if s in bucket and len(S)<12:continue
        if len(S)>=NSEQ:break
        ids.add(k['key']);bucket.add(s);S.append(k)
    F0=[grid(a,b)for a,b in ((5,1),(3,4),(6,4),(2,7),(3,3))]
    X=[F0]+[[m for m,*_ in u['layout']]for u in S]
    before=dict(preregistered_donors=DD,donors=sorted(R),missing_preregistered_donors=[76],harvest=counts,library=M,width_cases=widths,bank5_rows=len(schedule),bank5_selected=len(S),
         widths_with_legal_five_box_cut=int(sum(q['five_box_placements']>0 for q in widths)),
         five_best_area_headroom=K0[0]['optimistic_headroom']if K0 else None)
    save(D/'before_exact.json',before)
    print('library and preflight',len(M),len(widths),len(schedule),len(S),'best W gap',max(q['mixed']['width_improvement']for q in widths),flush=True)
    res=nonslicing(X)
    O=[]
    for i,(ms,V)in enumerate(zip(X,res)):
        k,n,tests,rot_mask,*c=V
        W1,W2,layout0=exact_slicing(ms);side0=max(W1,W2)
        assert k<=side0
        v=dict(source_case='control'if i==0 else S[i-1]['width'],n=sum(m['n']for m in ms),
               grid_equivalent_count=sum(m['n']for m in ms if m['src']==0),tested_order_and_bearing_assignments=tests,
               any_side=f(k),best_guillotine_side=f(side0),best_non_slicing_side=f(n)if rot_mask>=0 else None)
        if i>0:v.update(area_bound=S[i-1]['area_lb'],area_headroom=S[i-1]['optimistic_headroom'],S13=B[v['n']])
        if rot_mask>=0:
            J=[(m,(rot_mask>>j)&1,int(c[2*j]),int(c[2*j+1]))for j,m in enumerate(ms)]
            v['non_slicing_assembly']=evalr(J,B)
            if i==0 or n<side0 or fallback(v['n'],B,f(n)):
                verify.append((f"orderpair_case{i}",J))
        if i==0:
            v['grid_reference_only']=True
            assert rot_mask>=0
            verify.append(('asymmetric_grid_guillotine',layout0))
        v['same_box_DP_guillotine']=evalr(layout0,B)
        O.append(v)
    # Representative physical frontier plus exact best two scalar anchors, against matched controls.
    for mode,(q,V,U,G0) in [
        ('largest_count',max(geometric,key=lambda s:(s[0]['mixed']['n'],-s[0]['mixed']['box_side']))),
        ('most_score_leverage',max(geometric,key=lambda s:s[0]['mixed']['width_improvement'])),
        ('k23',min(geometric,key=lambda s:abs(s[0]['wall']-22.98))),
        ('k30',min(geometric,key=lambda s:abs(s[0]['wall']-29.98)))]:
        if mode in ('k23','k30')and family_key(V) in {family_key(v)for _,v in verify}:continue
        verify.append((mode,V))
        if mode=='most_score_leverage'and U and U[0][0] not in EX:
            verify.append((mode+'_one_control',U[1]));verify.append((mode+'_grid_control',[(G0,0,0,0)]))
    if special:
        for mode,(q,V) in [
            ('anisotropic_best_score',max(special,key=lambda r:r[0]['requires_one_actual_nonsquare']['width_improvement'])),
            ('anisotropic_max_count',max(special,key=lambda r:(r[0]['requires_one_actual_nonsquare']['n'],-r[0]['requires_one_actual_nonsquare']['box_side'])))]:
            if family_key(V) not in {family_key(v)for _,v in verify}:verify.append((mode,V))
    q0,V,U,G0=min(geometric,key=lambda s:abs(s[0]['wall']-22.98))
    if U and U[0][0] not in EX:verify.append(('k23_one_control',U[1]))
    verify.append(('k23_grid_control',[(G0,0,0,0)]))
    F=[];direct={}
    for name,V in verify:
        v=physical(V,R,D,name.replace('.','p'));n=v['n'];s=v['side']
        S0=B[n]
        r=dict(witness=name,S13=S0,width_improvement=S0-s,**v)
        F.append(r)
        if not name.startswith(('asymmetric_grid','orderpair_case0'))and fallback(n,B,s):
            if n not in direct or direct[n]['side']>s:direct[n]=r
    save(D/'receipt.json',dict(spec_sha=sha(ROOT/'preregister.json'),source_sha=SOURCE,baseline_side_sha=SIDES,
         full_preflight=before,five_box_non_slicing=O,saved_physical=F,distinct_exact_gain=sorted(direct.values(),key=lambda r:r['n']),
         dedup_direct_score_gain=math.fsum(e['width_improvement']/math.sqrt(n)for n,e in direct.items()),
         hypothetical_exact_witness_frame_score=projection([v for v in F if not v['witness'].startswith(('asymmetric_grid','orderpair_case0'))],B),
         no_pose_fitter=True,preflight_only=True))
    (D/'before_exact.json').unlink()
    print('official local direct',len(direct),'five',[(u['n'],u['best_guillotine_side'],u['best_non_slicing_side'])for u in O],
          'saved',[(e['n'],e['side'],e['width_improvement'])for e in F],flush=True)
if __name__=='__main__':main()
