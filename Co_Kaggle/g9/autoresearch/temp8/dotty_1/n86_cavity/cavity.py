"""Static nonrigid n86 cavity diagnostic: wall interval boxes, exact fixed-angle C-space, finite branches."""
import argparse, hashlib, heapq, itertools, json, math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
import ctypes as C
from autoresearch.common.geometry import groups,bounds
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact,wrap,gaps
from autoresearch.temp8.dotty_1.n92_collective.collective import center
from autoresearch.temp8.dotty_1.n92_lobes.topology_audit import peak

W=9.815535407
INC=9.8205354074967484
WALL=2e-8
PAIR=1e-8
BEAM=56
LOCAL=.55
CAP=44
SOURCE='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
V=np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]])
ROOT=Path(__file__).parent

def save(path,q):path.write_text(json.dumps(q,indent=2,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def unit(a):
    c,s=math.cos(a),math.sin(a)
    return V@np.array([[c,s],[-s,c]])
def h(t):return .5*(abs(np.cos(t))+abs(np.sin(t)))
def wallout(p,width=W):return (abs(p[:,:2])+h(p[:,2])[:,None]-width/2).max(1)
def sat(a,b):
    # Positive is separation, negative penetration, vectorized two pose banks.
    a=np.asarray(a);b=np.asarray(b)
    if a.ndim==1:a=a[None,:]
    if b.ndim==1:b=b[None,:]
    d=b[None,:,:2]-a[:,None,:2]
    A=a[:,None,2];B=b[None,:,2];C=A-B
    dx,dy=d[:,:,0],d[:,:,1]
    aa=np.maximum(abs(np.cos(A)*dx+np.sin(A)*dy),abs(-np.sin(A)*dx+np.cos(A)*dy))
    bb=np.maximum(abs(np.cos(B)*dx+np.sin(B)*dy),abs(-np.sin(B)*dx+np.cos(B)*dy))
    return np.maximum(aa,bb)-.5*(1+abs(np.sin(C))+abs(np.cos(C)))
def registrations(p):
    z=W/2-h(p[:,2])-WALL
    D=[np.unique(np.r_[-.046,0.,.046,p[:,i]-z,p[:,i]+z])for i in [0,1]]
    D=[np.sort(np.r_[v,(v[:-1]+v[1:])/2])for v in D]
    D=[v[abs(v)<=.046]for v in D]
    q=[]
    for x,y in itertools.product(*D):
        R=np.c_[abs(p[:,0]-x)>z+3e-15,abs(p[:,1]-y)>z+3e-15].any(1)
        if max(abs(x),abs(y))>.04599:continue # endpoints included to produce all open slabs
        q.append((int(R.sum()),float(abs(x)+abs(y)),float(x),float(y),R))
    q.sort(key=lambda i:(i[0],round(i[1],11),i[2],i[3]))
    low=q[0][0]
    x=q[0][2];y=q[0][3]
    alt=[r for r in q if r[0]==low and np.sign(r[2])==-np.sign(x) and np.sign(r[3])==-np.sign(y)]
    assert alt
    return q[0],alt[0],len(q)
def releases(p,forced,n,positive):
    # Entire obstruction set plus a matched number of incident contact-supported units.
    e,g=gaps(p);s=g>=-.051
    a=np.zeros((len(p),len(p)),bool)
    a[tuple(e[s].T)]=True;a|=a.T
    z=abs(wrap(p[:,2]))>.17
    k=a.sum(1)
    mix=(a&(z[:,None]!=z[None,:])).sum(1)
    chosen=forced.copy();ids=[]
    for _ in range((22 if n==86 else 23)-int(forced.sum())):
        front=(a&chosen[None,:]).sum(1)
        opts=np.flatnonzero(~chosen&(front>0))
        assert len(opts)
        # actual near-contact exposure, oriented load, and coupling to the prior cavity boundary
        load=1.0*k+2.25*mix+1.5*z+1.1*front
        ix=int(min(opts,key=lambda j:((-1 if positive else 1)*load[j],float(wallout(p)[j]),j)))
        chosen[ix]=True
        ids.append(dict(label=ix,load=float(load[ix]),incident_faces=int(k[ix]),
                        grain_bridge_faces=int(mix[ix]),contacts_to_already_released=int(front[ix]),tilted=bool(z[ix])))
    return chosen,ids
def angle_groups(p):
    # Pair own grains and their reflections, with synthetic bisections allowing independently mixed choices.
    old=sorted(wrap(p[:,2]))
    groups=[]
    for a in old:
        if not groups or abs(a-groups[-1][-1])>np.deg2rad(.02):groups.append([])
        groups[-1].append(float(a))
    A=[float(np.median(t))for t in groups]
    cand=np.r_[0.,A,-np.array(A),np.pi/4,-np.pi/4,
        [(a+b)*.5 for a,b in zip(A,A[1:])]]
    bank=[]
    for a in sorted(cand):
        if not bank or abs(a-bank[-1])>3e-7:bank.append(float(a))
    return bank,[(float(np.median(v)),len(v))for v in groups]

class Geos:
    def __init__(self):
        d=C.CDLL('libgeos_c.so.1')
        p=C.c_void_p
        self.d=d
        def call(name,a,r):
            fn=getattr(d,name);fn.argtypes=a;fn.restype=r
            setattr(self,name,fn)
        call('initGEOS',[p,p],None);self.initGEOS(None,None)
        for name,aa,rr in [
            ('GEOSWKTReader_create',[],p),('GEOSWKTReader_read',[p,C.c_char_p],p),
            ('GEOSGeoJSONWriter_create',[],p),('GEOSGeoJSONWriter_writeGeometry',[p,p,C.c_int],p),
            ('GEOSGeom_destroy',[p],None),('GEOSFree',[p],None),('GEOSUnaryUnion',[p],p),
            ('GEOSDifference',[p,p],p),('GEOSArea',[p,C.POINTER(C.c_double)],C.c_int)]:
            call(name,aa,rr)
        self.reader=self.GEOSWKTReader_create()
        self.writer=self.GEOSGeoJSONWriter_create()
    @staticmethod
    def poly(p):
        return 'POLYGON (('+','.join('%.17g %.17g'%tuple(q)for q in np.r_[p,p[:1]])+'))'
    def subtract(self,b,obs):
        a=self.GEOSWKTReader_read(self.reader,self.poly(b).encode())
        w='GEOMETRYCOLLECTION ('+','.join(self.poly(o)for o in obs)+')'
        m=self.GEOSWKTReader_read(self.reader,w.encode())
        u=self.GEOSUnaryUnion(m)
        h=self.GEOSDifference(a,u)
        assert a and m and u and h
        S=C.c_double()
        assert self.GEOSArea(h,C.byref(S))
        z=self.GEOSGeoJSONWriter_writeGeometry(self.writer,h,0)
        q=json.loads(C.string_at(z))
        self.GEOSFree(z)
        for j in (a,m,u,h):self.GEOSGeom_destroy(j)
        def polys(y):
            if y['type']=='Polygon':return [y['coordinates']]if y['coordinates']else []
            if y['type']=='MultiPolygon':return y['coordinates']
            if y['type']=='GeometryCollection':return [p for u in y['geometries']for p in polys(u)]
            return []
        return float(S.value),polys(q)
_G=None

def cspace(F,theta):
    # forbidden center = exterior square (+) reflected moving square, a true convex Minkowski polygon.
    s=W/2-h(theta)-WALL
    bounds0=np.array([[-s,-s],[-s,s],[s,s],[s,-s]])
    q=unit(theta)
    obs=[]
    for x,y,t in F:
        vv=(unit(t)[:,None,:]-q[None,:,:]).reshape(16,2)
        pts=(1+1.5e-8)*vv+np.array([x,y])
        obs.append(pts[ConvexHull(pts).vertices])
    global _G
    if _G is None:_G=Geos()
    area,polys=_G.subtract(bounds0,obs)
    R=[np.asarray(ring,dtype=float).reshape(-1,2)for p in polys for ring in p if len(ring)>=2]
    if not R:return dict(area=0.,components=0),np.empty((0,2)),np.empty((0,2))
    E=np.concatenate([q[:-1]for q in R]);D=np.concatenate([np.diff(q,axis=0)for q in R])
    keep=np.linalg.norm(D,axis=1)>1e-11
    return dict(area=area,components=len(polys),edges=int(keep.sum())),E[keep],D[keep]
def clamp_slot(x,a):
    r=W/2-h(a)-WALL
    y=np.clip(x,-r,r)
    return np.r_[y,a]
def candidate_bank(F,M):
    A,counts=angle_groups(np.r_[F,M]); planes=[]
    for a in A:
        s,E,D=cspace(F,a);planes.append((a,s,E,D))
    banks=[]
    for k,old in enumerate(M):
        x=old[:2];raw=[]
        ranked=sorted(planes,key=lambda q:(abs(wrap(q[0]-old[2])),q[0]))
        for f,(a,r,E,D) in enumerate(ranked):
            if len(E)==0:continue
            u=np.clip(np.sum((x-E)*D,axis=1)/np.sum(D*D,axis=1),0.,1.)
            Q=E+u[:,None]*D
            ii=np.argsort(np.linalg.norm(Q-x,axis=1),kind='stable')[:12]
            # Segment projection + nonsampled true face endpoint + finite interpolation along independent normals.
            pts=[clamp_slot(x,a)[:2]]
            for j in ii:
                pts.extend([Q[j],E[j],E[j]+D[j],Q[j]+.044*D[j]/np.linalg.norm(D[j]),
                            Q[j]-.044*D[j]/np.linalg.norm(D[j])])
            pts=np.asarray(pts)
            sq=(pts-x)**2; near=np.sum(sq,axis=1)<=LOCAL**2
            y=np.c_[pts[near],np.full(near.sum(),a)]
            if not len(y):continue
            s=sat(y,F).min(1)
            live=y[(wallout(y)<=-1e-10)&(s>=PAIR)]
            if f==0:
                live=np.r_[live,clamp_slot(x,old[2])[None,:]]
                live=live[sat(live,F).min(1)>=PAIR]
            if not len(live):continue
            rank=np.linalg.norm(live[:,:2]-x,axis=1)
            order=np.argsort(rank,kind='stable')
            chosen=[]; hash0=set()
            for j in order:
                key=tuple(np.round(live[j,:2]/.00008).astype(int))
                if key in hash0:continue
                hash0.add(key);chosen.append(live[j])
                if len(chosen)>=8:break
            raw.extend(chosen)
        # Retain geometry across all angles before using any aggregate cost rank.
        A0=np.asarray(raw).reshape(-1,3)
        if len(A0)>CAP:
            m=np.linalg.norm(A0[:,:2]-x,axis=1)+.09*abs(wrap(A0[:,2]-old[2]))
            selected=set()
            for a in np.unique(A0[:,2]):
                J=np.flatnonzero(abs(A0[:,2]-a)<1e-8);selected.add(int(min(J,key=lambda j:m[j])))
            for j in np.argsort(m,kind='stable'):
                selected.add(int(j))
                if len(selected)>=CAP:break
            A0=A0[sorted(selected)]
        banks.append(A0)
    return banks,dict(grains=counts,arrangements=[dict(angle=a,**r)for a,r,*_ in planes])
def candidates_simple(F,M):
    banks=[]
    for q in M:
        a=clamp_slot(q[:2],q[2])
        banks.append(a[None,:]if sat(a,F).min()>=PAIR else np.empty((0,3)))
    return banks

def finite_branches(F,M,bank):
    # Fixed option positions. No spec changes or continuous moves during this graph selection.
    b=np.concatenate(bank,axis=0);n=len(M)
    if not len(b):return [(tuple(),0,0.)],b,np.array([],dtype=int),dict(bank_count=0,beam_paths=0)
    L=np.r_[0,np.cumsum([len(x)for x in bank])]
    origin=np.repeat(np.arange(n),np.diff(L))
    gs=sat(b,b)
    conflict=[]
    moving=np.linalg.norm(b[:,:2]-M[origin,:2],axis=1)
    role=abs(wrap(b[:,2]-M[origin,2]))
    # Rank closeness *and* retain topology alternatives via a separate independent mode.
    for i in range(len(b)):
        bits=sum(1<<int(j)for j in np.flatnonzero((gs[i]<PAIR)|(origin==origin[i])))
        conflict.append(bits)
    domains=[sum(1<<i for i in range(L[j],L[j+1]))for j in range(n)]
    opts=[range(L[j],L[j+1])for j in range(n)]
    R=[];vis=0
    for mode in (0,1):
        order=sorted(range(n),key=lambda j:(len(bank[j]),float(-np.sum(gs[L[j]:L[j+1]]<PAIR))/max(1,len(bank[j])),
                                            (-1 if mode else 1)*j))
        state=[((1<<len(b))-1,tuple(),0.,0)]
        for t,k in enumerate(order):
            rest=order[t+1:]; states={};up=sum(domains[j]for j in rest)
            for mask,keep,err,dif in state:
                # Leaving a cage unfilled is a legal partial, never fabricate a tile.
                for j in itertools.chain((-1,),[j for j in opts[k]if (mask>>j)&1]):
                    if j==-1: q,p,e,z=mask&up,keep,err,dif
                    else:
                        q,p,e,z=(mask&~conflict[j]&up),keep+(j,),err+moving[j]+.18*role[j],dif+int(moving[j]>.020 or role[j]>.05236)
                    key=(q,len(p))
                    prior=states.get(key)
                    if prior is None or ((.095*z if mode else .008*z)-e)>((.095*prior[3] if mode else .008*prior[3])-prior[2]):
                        states[key]=(q,p,e,z)
            def value(r):
                q,p,e,z=r
                cap=len(p)+sum(bool(q&domains[i])for i in rest)
                return (cap,len(p),(.095 if mode else .008)*z-e,q.bit_count())
            vis+=len(states)
            state=heapq.nlargest(BEAM,states.values(),key=value)
        R.extend((k,j,e)for _,k,e,j in state)
    return R,b,origin,dict(bank_count=len(b),per_cage_sizes=np.diff(L).tolist(),beam_paths=len(R),visited=vis)

def entrant_banks(F,M,bank,A):
    # Fresh full unit scan around entire cavity if one legal site missing.
    # No model is fit. Use bank poses plus a common 2D subgrid and near-cage literal clipped poses.
    P=[]
    for a in [r['angle'] for r in A['arrangements']]:
        R=W/2-h(a)-WALL
        G=np.linspace(-R,R,89)
        u,v=np.meshgrid(G,G,indexing='ij')
        q=np.c_[u.ravel(),v.ravel(),np.full(len(u.ravel()),a)]
        P.extend([q[sat(q,F).min(1)>=-2e-10]])
    for q in M:
        for a in [0.,float(q[2])]:
            for dx,dy in itertools.product([-.032,-.012,-.004,0,.004,.012,.032],repeat=2):
                P.append(clamp_slot(q[:2]+[dx,dy],a)[None,:])
    P.extend(bank)
    P=np.concatenate(P);P=P[sat(P,F).min(1)>=-2e-10]
    return np.unique(np.round(P,13),axis=0)

def stats(Q):
    a=wallout(Q)
    e,g=gaps(Q);v=np.maximum(g,0.)
    return dict(n=len(Q),wall_peak=float(max(0.,max(a))),peak_true_SAT=float(max(v,default=0.)),
        overlap_squared=float(v@v),chords=[peak(Q,a)['explicit_polygon_load']for a in (0,1)])
def novelty(M,T):
    if not len(T):return 0
    d=np.linalg.norm(T[:,None,:2]-M[None,:,:2],axis=2)
    a=abs(wrap(T[:,None,2]-M[None,:,2]))
    return int(np.count_nonzero(~((d<=.020)&(a<=np.deg2rad(3))).any(1)))
def eval_branch(args):
    n,q,P,forced,arm=args
    chosen,add=releases(P,forced,n,arm!='low')
    F,M=P[~chosen],P[chosen]
    assert wallout(F).max()<=-1.e-9
    B,A=candidate_bank(F,M)
    allbank=B
    if arm=='clamp':B=candidates_simple(F,M)
    opt,b,origin,t=finite_branches(F,M,B)
    k=max(map(lambda x:len(x[0]),opt))
    opt=[s for s in opt if len(s[0])==k]
    opt.sort(key=lambda r:(-.07*r[1]+r[2],r[0]))
    Q=None
    P85=None
    prec=None
    distinct=set()
    trial=[]
    if len(F)+k>=85:E=entrant_banks(F,M,allbank,A)
    else:E=np.empty((0,3))
    for ids,_,err in opt[:20]:
        key=tuple(sorted(ids))
        if key in distinct:continue
        distinct.add(key)
        T=b[list(ids),:]
        S=np.r_[F,T]
        nov=novelty(M,T)
        if len(S)>86:
            # n87 donor is never an n87 objective: keep strongest structural n86 only, drop one patch tile.
            j=int(np.argmin(np.max(abs(T[:,:2]),axis=1)))
            S=np.r_[F,np.delete(T,j,axis=0)];T=np.delete(T,j,axis=0);nov=novelty(M,T)
        quality=(len(S),nov,-err)
        if Q is None or quality>Q[0]:Q=(quality,S)
        if len(S)==86:
            # even a legal full count keeps an entrant stress comparator from leave-one-out.
            J=range(min(5,len(T)))
            bases=[(np.r_[F,np.delete(T,j,axis=0)],np.delete(T,j,axis=0))for j in J]
        elif len(S)==85:bases=[(S,T)]
        else:bases=[]
        for X,patch in bases:
            nov=novelty(M,patch)
            y=sat(E,patch)
            p=np.maximum(-y,0.)
            biggest=p.max(1);ss=np.sum(p*p,axis=1)
            order=np.lexsort((np.arange(len(E)),ss,biggest))[:5]
            for j in order[:2]:
                K=np.r_[X,E[j][None,:]]; met=stats(K)
                met['with_frozen_exterior_overlap']=float(max(0.,-sat(E[j],F).min()))
                met['novel_patch_positions']=nov
                met['entrant_pose']=E[j].tolist()
                gate=(nov>=5 and met['peak_true_SAT']<=.0075 and met['wall_peak']<=1.e-10 and
                      max(met['chords'])<=W+.006 and met['overlap_squared']<=.000150 and
                      met['with_frozen_exterior_overlap']<=2e-8)
                likelihood=(gate,-met['peak_true_SAT'],-met['overlap_squared'],nov)
                if prec is None or likelihood>prec[0]:prec=(likelihood,met,X,K)
                trial.append((float(biggest[j]),nov))
    if Q is None:Q=((len(F),0,0.),F)
    rec=dict(source_n=n,phase=q,arm=arm,forced=np.flatnonzero(forced).tolist(),
             release=np.flatnonzero(chosen).tolist(),exterior=np.flatnonzero(~chosen).tolist(),
             additions=add,mean_extra_load=float(np.mean([d['load']for d in add])),
             geometry=stats(Q[1]),novel_patch_positions=Q[0][1],beam=t,configuration=A,
             near_full_trials=len(trial), entrant_bank_count=len(E))
    if prec is not None:
        rec['literal_entrant']=prec[1]
        rec['near_gate_before_control']=bool(prec[0][0])
        P85=prec[2]
    return rec,Q[1],P85

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("out",type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    assert sha(z.baseline)==SOURCE
    sources={};R=[];jobs=[]
    for n,r in groups(z.baseline):
        if n>87:break
        if n not in (86,87):continue
        P=center(np.asarray(r,float));P[:,2]=wrap(P[:,2])
        good=exact(P+np.r_[W/2,W/2,0.],W,D,f'warm{n}_original')
        assert good['side'] and good['side']<max(bounds(P)[2]-bounds(P)[0],bounds(P)[3]-bounds(P)[1])+.0001
        good['source_original_routes']=routes(n,r)
        sources[n]=good
        *regs,num=registrations(P)
        for k,r in enumerate(regs):
            nf,_,x,y,forced=r
            q=P.copy();q[:,:2]-=[x,y]
            R.append(dict(n=n,registration=k,xy=[x,y],required=nf,candidate_wall_rectangles=num))
            for s in ('high','low','clamp'):jobs.append((n,k,q,forced,s))
    results=[]
    with ProcessPoolExecutor(max_workers=2)as pool:
        for j,(r,Q,B) in enumerate(pool.map(eval_branch,jobs)):
            n,k,t=r['source_n'],r['phase'],r['arm']
            b=exact(Q+np.r_[W/2,W/2,0.],W,D,f'case{n}_{k}_{t}_best')
            r['best_exact']=b
            if B is not None and len(B)==85 and not np.array_equal(Q,B):
                r['precursor_base_exact']=exact(B+np.r_[W/2,W/2,0.],W,D,f'case{n}_{k}_{t}_precursor_base')
            results.append(r)
            p=r.get('literal_entrant',{}).get('peak_true_SAT')
            print(n,k,t, len(Q), b.get('side'), r['novel_patch_positions'],p,flush=True)
    follow=False; offers=[]
    for r in results:
        e=r['best_exact'];s=e['side']
        if s and e['n']==86 and s<INC:offers.append(e)
        if r['arm']!='high' or not r.get('near_gate_before_control',False):continue
        base=r.get('precursor_base_exact')or e
        M=r['literal_entrant']['peak_true_SAT']
        peers=[q for q in results if q['source_n']==r['source_n'] and q['phase']==r['phase']and q['arm']!='high']
        stronger=all(p['geometry']['n']<85 or (p['geometry']['n']==85 and (not p.get('literal_entrant') or p['literal_entrant']['peak_true_SAT']>M+1.e-6))for p in peers)
        follow=follow or (stronger and base['side'] and base['side']<=W and base['center_expansion']<=1.8e-7)
        r['wins_physical_control']=bool(stronger)
    save(D/'receipt.json',dict(spec_sha256=sha(ROOT/'preregister.json'),amendment_sha256=sha(ROOT/'registrations_note.json'),
         sources=sources,wall_registrations=R,results=results,offers=offers,qualifies_for_followup=bool(follow or offers),
         optimizer_used=False,scope='bounded finite split-cage coverage, no geometry fit, no global bound'))
if __name__=='__main__':main()
