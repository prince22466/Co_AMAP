"""Generate n43 starts from independent lattice-free polyomino modules and corner tile banks."""
import argparse,ctypes as C,itertools,json,math,sys,hashlib,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc
from ..ultra_exchange.multi_exchange import h,gap,gap_pairs,release,gate
from ..vacancy_relax import repair_uniform,check
S=Path(__file__).parent
native=C.CDLL(str(S.resolve()/'clique.so')).solve
iptr=np.ctypeslib.ndpointer(np.int32,flags='CONTIGUOUS')
native.argtypes=[C.c_int,C.c_int,C.c_int,iptr,iptr,C.c_int,iptr,iptr];native.restype=C.c_int
def rot(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,s],[-s,c]])
def polyominoes():
    base={}
    def add(name,p):
        p=np.array(p,float);p-=(p.min(axis=0)+p.max(axis=0))/2; base[name]=p
    for m in range(2,6):
        for n in range(2,5):
            zs=list(itertools.product(range(m),range(n)))
            add(f'box{m}{n}',zs)
            if min(m,n)>2:
                add(f'bevel{m}{n}',[p for p in zs if p!=(m-1,n-1)])
                add(f'lug{m}{n}',[p for p in zs if p!=(m-1,n-1) and p!=(0,0)])
    for m in range(3,6):
        for ll in range(2,4):
            add(f'corner{m}{ll}',[(i,j) for i in range(m) for j in range(m) if min(i,j)<ll])
            add(f'step{m}{ll}',[(i,j) for i in range(m) for j in range(m) if abs(i-j)<ll])
    for shape,p in {
          'L4':[(0,0),(0,1),(0,2),(1,0)],
          'T4':[(0,1),(1,1),(2,1),(1,0)],
          'Z4':[(0,0),(1,0),(1,1),(2,1)],
          'W5':[(0,0),(1,0),(1,1),(2,1),(2,2)],
          'arc6':[(0,1),(1,0),(1,1),(2,0),(2,1),(3,1)],
          'diamond12':[(i,j) for i in range(4) for j in range(4) if (i,j) not in [(0,0),(0,3),(3,0),(3,3)]]
        }.items(): add(shape,p)
    return base
def bank(L):
    s=L-1-math.floor(L-1)
    w=(0.,s,.5*s)
    ls=np.unique(np.round([.5+i+a for i in range(int(L)) for a in w],12))
    axis=np.array([(x,y,0.) for x in ls for y in ls if .5-2e-10<=x<=L-.5+2e-10 and .5-2e-10<=y<=L-.5+2e-10])
    return axis
def graph(p,tau):
    if not len(p):return np.empty(0,np.int32),np.empty(0,np.int32)
    i,j=cKDTree(p[:,:2]).query_pairs(1.415,output_type='ndarray').T
    m=gap_pairs(p[i],p[j]) < -tau-2e-8
    return np.array(i[m],np.int32),np.array(j[m],np.int32)
def graph_pick(p,i,j,k,budget):
    if not len(p):return p,False,0
    pos=np.empty(len(p),dtype=np.int32);info=np.empty(2,dtype=np.int32)
    c=native(len(p),k,len(i),i,j,budget,pos,info)
    if c<0:raise ValueError(len(p))
    return p[pos[:c]],bool(info[0]),int(info[1])
def prefilt(p,i,j,keep):
    idx=np.full(len(p),-1,dtype=np.int32)
    idx[keep]=np.arange(sum(keep))
    q=keep[i]&keep[j]
    return p[keep],idx[i[q]],idx[j[q]]
def tl(a,tau,L,origin,b,mirror,wall):
    p=a.copy()
    if mirror:p[:,0]*=-1
    v=p@rot(b)
    l=v.min(axis=0)+(-h(b));r=v.max(axis=0)+h(b)
    diff=L-(r-l)
    if min(diff)<0:return None
    uv=np.array(origin)
    if wall is not None:uv[wall//2]=wall%2
    v+=uv*diff-l
    return np.c_[v,np.full(len(v),b)]
def arm(i,u,library,L):
    names=tuple(library); m=len(names)
    a=names[int(u[0]*m)]
    b=names[int(u[5]*m)]
    v=tl(library[a],0,L,u[1:3],(u[3]-.5)*np.pi/2+(np.pi/2)*(i%4),u[4]>.5,(i//13)%4 if (i//7)%3==0 else None)
    if v is None:return None,None
    if i%7==0:return v,a
    w=tl(library[b],0,L,u[6:8],(u[8]-.5)*np.pi/2+(np.pi/2)*((i//2)%4),u[9]>.5,(i//11)%4 if i%3==0 else None)
    if w is None or np.min(gap(v,w)) < -0.07:return None,None
    return np.r_[v,w],a+'+'+b
def proof(p,path):
    q,_=repair_uniform(p)
    rows,sp=check(q)
    if rows is None:return None
    return dict(side=sp,gate=gate(path,len(p),rows))
def control(out):
    a=math.sqrt(.5);L=4+4*a
    diamond=np.array([[(i-j)*a+L/2,(i+j-3)*a+L/2,np.pi/4] for i in range(4) for j in range(4)])
    corners=[]
    for ix,iy in itertools.product((0,1),repeat=2):
        corners.extend([(L-x-.5 if ix else x+.5,L-y-.5 if iy else y+.5,0.) for x in range(3) for y in range(3-x)])
    p=np.asarray(corners)
    v=bank(L);v=np.unique(np.round(np.r_[v,p],11),axis=0);i,j=graph(v,0.)
    keep=np.min(gap(v,diamond),axis=1)>=-2e-8
    q,k,b=prefilt(v,i,j,keep);filled,timed,nodes=graph_pick(q,k,b,24,200000)
    assert len(filled)==24, (len(filled),nodes,timed)
    return dict(source='analytic generated 4x4 diamond + four corner triangles',filler_count=len(filled),fill_nodes=nodes,**proof(np.r_[diamond,filled],out/'control40.csv'))
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    a.add_argument('--sampler',type=int,default=10)
    a.add_argument('--budget',type=int,default=3500)
    args=a.parse_args()
    o=Path(args.out);o.mkdir(parents=True,exist_ok=True)
    L=6.98;n=43;started=time.time()
    data=dict(control=control(o),box=L,target=n,counts={},records=[],refits=[])
    print('control',data['control']['side'],flush=True)
    base=bank(L);lib=polyominoes()
    tau0=(0.,.07)
    graphbase={t:graph(base,t) for t in tau0}
    seen={}
    shortest=[]
    samples=qmc.Sobol(d=10,scramble=True,seed=433253).random_base2(args.sampler)
    # First 13 recipes span near-canonical independent four- and five-wide staircase modules.
    xs=[]
    for ang in np.linspace(np.pi/4-.08,np.pi/4+.08,13):
        for m in ('box44','box54','bevel54','lug54','step53','corner53','diamond12'):
            v=tl(lib[m],0,L,(.5,.5),ang,False,None)
            if v is not None:xs.append((v,m+'-center'))
    xs.extend(arm(i,u,lib,L) for i,u in enumerate(samples))
    for k,(p,name) in enumerate(xs):
        if p is None:continue
        sizes={}
        for tau in tau0:
            ig,jg=graphbase[tau]
            g=gap(p,p);np.fill_diagonal(g,1.)
            if np.min(g)<-tau-2e-8:continue
            keep=np.min(gap(base,p),axis=1)>=-tau-2e-8
            q,i,j=prefilt(base,ig,jg,keep)
            if len(q)+len(p)<max(seen.get(tau,0),35):continue
            fill,hit,nodes=graph_pick(q,i,j,36,args.budget)
            count=len(p)+len(fill)
            sizes[str(tau)]=dict(count=count,hit=hit,nodes=nodes)
            w=np.r_[p,fill]
            if count>seen.get(tau,0):
                seen[tau]=count; print('higher',k,name,tau,count,flush=True)
            if count>=max(39,seen.get(tau,0)-1):
                g=gap(w,w)
                np.fill_diagonal(g,0.)
                loss=float(np.square(np.minimum(g,0.)).sum()/2)
                shortest.append((count,loss,w,k,name,tau))
        data['records'].append([k,name,sizes])
    print('best counts',seen,'elapsed',time.time()-started,flush=True)
    data['counts']=seen
    raw_sorted=sorted([x for x in shortest if x[5]==0.],key=lambda t:(-t[0],t[1]))
    if raw_sorted:
        p=raw_sorted[0][2]
        data['best_strict']=proof(p,o/'best_strict.csv')
    for count,loss,p,i,name,tau in sorted(shortest,key=lambda t:(-t[0],t[1]))[:12]:
        # Birth sites absent from each mixed configuration are chosen by minimal
        # separating-axis penalty, with independent signs of tilt.
        q=p.copy()
        rng=np.random.default_rng(433283+i)
        while len(q)>n:
            G=np.minimum(gap(q,q),0.)
            np.fill_diagonal(G,0.)
            rank=np.sum(G*G,axis=1)-.0002*abs(np.sin(2*q[:,2]))
            q=np.delete(q,np.argmax(rank),axis=0)
        pilots=np.r_[base,np.c_[rng.uniform(.68,L-.68,(500,2)),rng.uniform(-np.pi/4,np.pi/4,size=500)]]
        while len(q)<n:
            g=np.minimum(gap(pilots,q),0.)
            err=np.sum(g*g,axis=1)
            q=np.r_[q,pilots[np.argmin(err)][None,:]]
        rows,verified,stages=release(q,L)
        rec=dict(name=name,start_count=count,loss=loss,refit=verified,stages=stages)
        print('refit',rec['name'],rec['start_count'],rec['refit'],flush=True)
        if rows is not None and (not data.get('best') or verified<data['best']['side']):
            data['best']=dict(side=verified,result=gate(o/'best_43.csv',43,rows))
        data['refits'].append(rec)
    data['elapsed']=time.time()-started
    (o/'receipt.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':main()
