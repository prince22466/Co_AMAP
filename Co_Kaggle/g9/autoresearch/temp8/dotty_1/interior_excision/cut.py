"""Owned-only inward strip surgery; compare exact matched outer and independent phases."""
import argparse, heapq, itertools, json, math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups,bounds,grid_side
from autoresearch.common.score_official import load_sides
from autoresearch.temp8.dotty_1.n115_material_transport.transport import exact,gaps
from autoresearch.temp8.dotty_1.n86_cavity.cavity import sat,sha,save

ROOT=Path(__file__).parent
SOURCE='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
SIDES='82b14f99d588757569c19df1f50dab70fbea953817cec546c862c59aeefcaac8'
EPS=1.5e-8
POST=3e-7
PAD=3.0e-6
REENTRY=16
OMIT={38,82,84,86,91,92,101,115,155,161,175,190,212,219,242,271,274,318}

def h(A):return .5*(abs(np.cos(A))+abs(np.sin(A)))
def inp(p):
    q=p.copy()
    lo,hi=np.asarray(bounds(q)[:2]),np.asarray(bounds(q)[2:])
    q[:,:2]-=lo
    return q,hi-lo
def endpoints(p,d,x0,x1):
    # Closed guarded event cells: endpoint itself and both neighboring open cells.
    x=np.unique(np.clip(np.r_[x0,x1,p],x0,x1));mid=(x[:-1]+x[1:])*.5
    return np.sort(np.r_[x,mid])
def bits(B):
    K=np.packbits(B,axis=1,bitorder="little")
    return [int.from_bytes(memoryview(row),'little')for row in K]
def ids(z,n):
    l=[]
    while z:
        j=z&-z;l.append(j.bit_length()-1);z^=j
    return np.asarray(l,dtype=int)

def phases(p,a,span,d):
    L=span-d
    z=p[:,a]
    g=h(p[:,2])
    s0=z+g+EPS;s1=z-g-EPS-d
    X=endpoints(np.r_[s0,s1],d,.68,L-.68)
    A=bits(s0[None,:]<=X[:,None]+5e-13)
    B=bits(s1[None,:]>=X[:,None]-5e-13)
    seen=set();Z=[]
    for x,f,g in zip(X,A,B):
        if not (f and g)or (f,g)in seen:continue
        assert (f&g)==0
        seen.add((f,g));Z.append((float(x),f,g,(f|g).bit_count(),f|g))
    return sorted(Z,key=lambda r:(-r[3],abs(r[0]-L/2),r[0])),len(X)
def crop_phases(p,a,span,W):
    z=p[:,a];g=h(p[:,2])
    # Allow every translated W-wide interval, incl. beyond donor wall if that dimension is shorter.
    a0=z+g+EPS-W;b0=z-g-EPS
    X=np.unique(np.r_[a0,b0])
    B=bits((a0[None,:]<=X[:,None]+5e-13)&(b0[None,:]>=X[:,None]-5e-13))
    seen=set();L=[]
    for x,f in zip(X,B):
        if not f or f in seen:continue
        seen.add(f);L.append((float(x),f,f.bit_count()))
    return sorted(L,key=lambda r:(-r[2],abs(r[0]-(span-W)/2),r[0])),len(X)
def close_best(X,Y):
    n=0
    best=None
    tested=0
    for x in X:
        if x[3]<=n:break
        for y in Y:
            if y[3]<=n:break
            tested+=1
            keep=x[4]&y[4]
            c=keep.bit_count()
            if c<=n:continue
            if (x[1]&y[1]) and (x[1]&y[2]) and (x[2]&y[1]) and (x[2]&y[2]):
                best=(x,y,keep);n=c
    return best,tested
def crop_best(X,Y):
    n=0
    best=None
    tested=0
    for x in X:
        if x[2]<=n:break
        for y in Y:
            if y[2]<=n:break
            tested+=1
            q=x[1]&y[1]
            c=q.bit_count()
            if c>n:n=c;best=(x,y,q)
    return best,tested
def coords(p,arm,pair,d):
    x,y,b=pair;I=ids(b,len(p));Q=p[I].copy()
    if arm=='outer':
        Q[:,:2]-=[x[0],y[0]]
    else:
        for j,r in enumerate((x,y)):
            hi=r[2]
            take=np.array([bool((hi>>int(k))&1)for k in I])
            Q[take,j]-=d[j]-POST
    return Q,I
def descriptor(p,arm,pair,d,W,trace):
    Q,I=coords(p,arm,pair,d)
    u,v,w,t=bounds(Q)
    ext=[float(u),float(v),float(w),float(t)]
    box=max(w-u,t-v)
    e,g=gaps(Q);v=float(-g.max(initial=-math.inf))
    assert v>=-2e-8 and box<=W+5e-10,(arm,box,W,v)
    x,y,b=pair
    q=dict(arm=arm,n=len(Q),side=box,bbox=ext,angles_tilted=int((abs((Q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)>.17).sum()),
            phase=[x[0],y[0]],raw_selected=list(map(int,I)),raw_min_SAT_slack=v,detail=trace)
    if arm!='outer':
        q['quadrants']=[(a&b).bit_count()for a in x[1:3]for b in y[1:3]]
    return q

def scan(job):
    n,raw,mode,L=job;p,sp=inp(raw)
    W=L-PAD
    ds=np.maximum(sp-W+POST,.08)
    X,nx=phases(p,0,sp[0],ds[0]);Y,ny=phases(p,1,sp[1],ds[1])
    if not X or not Y:return None
    joint,it=close_best(X,Y)
    ind=(X[0],Y[0],X[0][4]&Y[0][4])
    O,ox=crop_phases(p,0,sp[0],W);R,oy=crop_phases(p,1,sp[1],W)
    out,ot=crop_best(O,R)
    if joint is None or ind[2]==0 or out is None:return None
    q=dict(source=n,source_span=list(map(float,sp)),target_width=L,removed_actual_widths=list(map(float,ds-POST)),mode=mode,
           joint_event_cell_bounds=[nx,ny],joint_unique_axis_masks=[len(X),len(Y)],
           outer_event_cell_bounds=[ox,oy],outer_unique_axis_masks=[len(O),len(R)],
           raw_joint_cartesian_pairs=len(X)*len(Y),inspected_unpruned_joint_pairs=it,
           raw_outer_cartesian_pairs=len(O)*len(R),inspected_unpruned_outer_pairs=ot,
           arms=[descriptor(p,a,b,ds,L,hint) for a,b,hint in
                 [('joint',joint,'paired exact max count under nonempty quadrants'),
                  ('independent',ind,'exact 1D count on each axis, center-nearest tie'),
                  ('outer',out,'paired exact best ordinary translated crop')]])
    return q

def projection(n,L,B):
    candidates={}
    for t in range(int(33-L)):
        k=min(1000,n+t*(2*math.floor(L)+t));w=L+t+(2e-6 if t else 0.)
        j0=max(1,n-2) if t==0 else max(1,k-2)
        for j in range(j0,k+1):
            if j in OMIT or w<math.sqrt(j)-1e-8:continue
            g=(B[j]-w)/math.sqrt(j)
            if g>0:candidates[j]=max(candidates.get(j,0.),g)
    return dict(count=len(candidates),saving=float(sum(candidates.values())),unique_counts=sorted(candidates))
def scores(row,B):
    n=row['n'];L=row['side']
    row['gain_at_equal_n']=(B[n]-L)/math.sqrt(n)if n not in OMIT else None
    ms=[dict(n=k,side_delta=B[k]-L,score_gain=(B[k]-L)/math.sqrt(k),missing=k-n)
        for k in range(max(1,n-2),min(1000,n+2)+1) if k not in OMIT and L>=math.sqrt(k)-5e-9]
    row['nearby_destinations']=ms
    best=max(ms,key=lambda a:a['score_gain'],default=dict(n=n,score_gain=-1.,side_delta=-1.,missing=0))
    poss=[r for r in ms if r['missing']>0 and r['side_delta']>=.005]
    b=max(poss,key=lambda r:r['score_gain'],default=None)
    row['best_nearby']=best
    row['best_potential_missing']=b
    return row

def restore(whole,layout,arm,W):
    p,ds0=inp(whole)
    F=p[np.asarray(arm['raw_selected'],int)].copy()
    d=np.asarray(layout['removed_actual_widths'])
    phase=np.asarray(arm['phase']);t=arm['arm']
    Z=set(arm['raw_selected']);gu=9e-8
    if t=='outer':
        F[:,:2]-=phase;maxbox=W
    else:
        for a in range(2):
            F[F[:,a]>phase[a]+.20,a]-=d[a]
        maxbox=W
    ext=bounds(F);assert np.max(np.abs(np.asarray(ext)-arm['bbox']))<=1e-9
    raw=[];old=[]
    # Unequal seam-axis freedom still uses the original full tile bearing.
    o=np.array([-0.15,-.045,0.,.045,.15])
    offs=np.array(list(itertools.product(o,repeat=2)))
    for i,base in enumerate(p):
        if i in Z:continue
        e=h(base[2]);x=base[:2]
        if t=='outer':anchors=[x-phase]
        else:
            sides=[]
            for a in range(2):
                k=phase[a]
                if x[a]+e<k:sides.append([0.])
                elif x[a]-e>k+d[a]:sides.append([d[a]])
                else:sides.append([0.,d[a]])
            anchors=[x-np.asarray(dd) for dd in itertools.product(*sides)]
            closest=np.array([min(anchors,key=lambda s:abs(s[a]-phase[a]))[a]for a in range(2)])
            anchors.extend([np.r_[phase[0],closest[1]],np.r_[closest[0],phase[1]],phase.copy()])
        cand=np.concatenate([np.clip(z+offs,e+gu,maxbox-e-gu)for z in anchors],axis=0)
        cand=np.unique(np.round(cand,13),axis=0)
        raw.extend(np.c_[cand,np.full(len(cand),base[2])])
        old.extend([i]*len(cand))
    if not raw:return F,dict(attempted=0,eligible=0,added=0,best_base_entrant_signed_gap=None,added_ids=[])
    X=np.asarray(raw);I=np.asarray(old)
    s=np.concatenate([sat(c,F).min(1)for c in np.array_split(X,1+len(X)//192)])
    wall=(np.minimum(X[:,:2],maxbox-X[:,:2])-h(X[:,2])[:,None]).min(1)
    margin=np.minimum(s,wall)
    ok=np.flatnonzero(margin>=1.5e-8)
    if not len(ok):return F,dict(attempted=len(X),eligible=0,added=0,best_base_entrant_signed_gap=float(margin.max()),added_ids=[])
    Q=X[ok];H=I[ok];G=margin[ok]
    # Nonlinear-free occupancy with one old full label at most once.
    adj=sat(Q,Q)
    F0=(adj>=1.5e-8)&(H[:,None]!=H[None,:])
    ct=F0.sum(1)
    outcomes=[]
    for order in (np.lexsort((np.arange(len(G)),-ct,-G)),np.lexsort((np.arange(len(G)),-G,-ct)),
                  np.lexsort((np.arange(len(G)),-G,H)),np.lexsort((np.arange(len(G)),-G,-H))):
        take=[];live=np.ones(len(G),bool)
        for j in order:
            if live[j]:
                take.append(int(j));live&=F0[j]
        outcomes.append(take)
    keep=max(outcomes,key=lambda j:(len(j),sum(G[j])))
    return np.r_[F,Q[keep]],dict(attempted=len(X),eligible=len(ok),added=len(keep),
         best_base_entrant_signed_gap=float(margin.max()),added_ids=H[keep].tolist(),
         added_wall_and_base_margins=G[keep].tolist())

def selection(sources):
    H=[n for n in sources if 28<=n<=320 and n not in OMIT]
    K={}
    for n,r in sources.items():
        if n>320 and n not in OMIT:
            v=max(inp(r)[1]); K.setdefault(math.floor(v),[]).append(n)
    for k in K:H.extend(sorted(K[k],reverse=True)[:4])
    return sorted(set(H))

def canonical(records):
    return [(J,r)for J in records for r in J['arms']]
def sc(e):
    m=e[1]['best_nearby'];s=e[1]['gain_at_equal_n']
    return (m['score_gain']-.00010*max(0,m['missing']),s if s is not None else -1.,e[1]['n'])
def fromrow(raw,J,r):
    p,sp=inp(raw);F=p[np.asarray(r['raw_selected'],int)].copy()
    if r['arm']=='outer':F[:,:2]-=r['phase']
    else:
        for a in range(2):F[F[:,a]>r['phase'][a]+.20,a]-=J['removed_actual_widths'][a]
    return F
def fitfree(J,P,B):
    ret=[]
    for r in J['arms']:
        Q,t=restore(P,J,r,J['target_width']-PAD)
        e,g=gaps(Q)
        assert np.max(g,initial=0.)<=2e-8
        lo,hi=np.asarray(bounds(Q)[:2]),np.asarray(bounds(Q)[2:])
        L=float(max(hi-lo));assert L<=J['target_width']+2e-8
        t.update(arm=r['arm'],n=len(Q),side=L,peak_SAT_overlap=float(np.max(g,initial=0.)))
        oldn=r['n']
        scores(t,B)
        per=[]
        # Require a full-size, comfortably fitting witness and ≥.005 headroom even if 1 or 2 short.
        if t.get('best_base_entrant_signed_gap') is not None and t['best_base_entrant_signed_gap']>=.001:
            for a in t['nearby_destinations']:
                if a['missing']in (1,2)and a['side_delta']>=.005:
                    d=projection(a['n'],L,B)
                    if d['saving']>=.0015:per.append(dict(destination=a,conditional_projection=d))
        t['count_short_physical_gates_before_exact']=per
        ret.append((t,Q))
    return ret
def control(P,n,mode,L,D):
    r=scan((n,P,mode,L))
    assert r is not None
    m=[]
    for a in r['arms']:
        q=fromrow(P,r,a)
        E=exact(q,L,D,mode+'_'+a['arm'])
        assert E['side'] and E['side']<=L
        m.append(E)
    return dict(name=mode,retained=[a['n']for a in r['arms']],witnesses=m)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("summary",type=Path);a.add_argument("out",type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    assert sha(z.baseline)==SOURCE and sha(z.summary)==SIDES
    B={n:float(v)if v else grid_side(n)for n,v in load_sides(z.summary).items()}
    assert abs(sum(B[i]/math.sqrt(i)-1. for i in B)-22.077132078057012)<1e-10
    R={n:np.asarray(raw,float)for n,raw in groups(z.baseline)}
    keys=selection(R)
    J=[]
    for k in keys:
        v=max(inp(R[k])[1])
        for mode,w in [('unit',v-1.),('point70',v-.70),('floor',math.floor(v)-5e-5)]:
            if w<v-4e-6:J.append((k,R[k],mode,float(w)))
    S=[]
    with ProcessPoolExecutor(max_workers=2)as pool:
        for r in pool.map(scan,J,chunksize=4):
            if r:
                for q in r['arms']:scores(q,B)
                S.append(r)
    print('scope',len(keys),len(J),len(S),'paired events',sum(r['raw_joint_cartesian_pairs'] for r in S),flush=True)
    C=[]
    q=np.array([[float(x)+.5,float(y)+.5,0.]for x,y in itertools.product(range(7),repeat=2)])
    C.append(control(q,49,'grid_control',6.0001,D))
    q=np.array([[x+.5,y+.5,0.]for x,y in itertools.product([0.,1.,2.,4.,5.,6.],repeat=2)])
    C.append(control(q,36,'spaced_cross_control',6.0001,D))
    assert C[0]['retained']==[36,36,36] and C[1]['retained'][:2]==[36,36] and C[1]['retained'][2]<=25,C
    cp=[(r['source'],r['mode'])for r in S if r['source']==182]
    compare=sorted([(j,r)for j,r in canonical(S)if r['arm']=='joint'],key=sc,reverse=True)
    finalists=[]
    seen=set()
    for j in [r for r in S if r['source']==182]+[a for a,_ in compare]:
        # At most one repeated nonreference donor; prioritize distinct geometry and distinct destinations.
        if j['source']in seen and j['source']!=182:continue
        seen.add(j['source']);finalists.append(j)
        if len(finalists)>=REENTRY:break
    T=[];exact_queue=[];refill_bank=[]
    for j in finalists:
        rr=fitfree(j,R[j['source']],B)
        for r,P in rr:
            refill_bank.append((j,r,P,'reentry'))
            if (j['source']==182 and j['mode']=='unit')or r.get('count_short_physical_gates_before_exact') or any(
                x['side_delta']>2e-6 and x['missing']<=0 for x in r['nearby_destinations']):
                exact_queue.append((j,r,P,'reentry'))
        T.append(dict(source=j['source'],mode=j['mode'],width=j['target_width'],
                      prior_counts=[r['n']for r in j['arms']],case_stats=[r for r,P in rr]))
    for j,r in canonical(S):
        if any(a['side_delta']>2e-6 and a['missing']<=0 for a in r['nearby_destinations']):
            exact_queue.append((j,r,fromrow(R[j['source']],j,r),'base'))
    # Audit representative edges of the physical evidence, not all incidental large partials.
    for arm in ('joint','independent','outer'):
        candidates=[(j,r)for j,r in canonical(S)if r['arm']==arm]
        j,r=max(candidates,key=lambda x:(x[1]['n'],-x[1]['side']))
        exact_queue.append((j,r,fromrow(R[j['source']],j,r),'base'))
    exact_queue.append(max(refill_bank,key=lambda x:(x[1]['added'],x[1]['n'],-x[1]['side'])))
    # Survive a VM/validator interruption without confusing the physical screen or partial validation with a score.
    save(D/'screening_checkpoint.json',dict(spec_sha256=sha(ROOT/'preregister.json'),cases=S,
          calibrations=C,no_fit_reentry=T,exact_queue=[dict(source=j['source'],mode=j['mode'],arm=r['arm'],kind=s,n=len(Q))for j,r,Q,s in exact_queue]))
    print('pre-serialize',[(j['source'],j['mode'],r['arm'],s,len(Q))for j,r,Q,s in exact_queue],flush=True)
    verified=[];direct={};near=[];done=set()
    for j,r,Q,source in exact_queue:
        key=(j['source'],j['mode'],r['arm'],source)
        if key in done:continue
        done.add(key)
        name='source%d_%s_%s_%s'%key
        v=exact(Q,j['target_width'],D,name)
        if not v['side']:continue
        verified.append(dict(source=j['source'],mode=j['mode'],arm=r['arm'],phase_type=source,**v))
        if v['side']<=j['target_width'] and r.get('count_short_physical_gates_before_exact'):
            near.append(dict(situation=[j['source'],j['mode'],r['arm']],base=v,
                 projected_only=r['count_short_physical_gates_before_exact']))
        I={len(Q),*(a['n']for a in r['nearby_destinations']if a['missing']<0 and a['side_delta']>2e-6)}
        for m in I:
            if m in OMIT or B[m]-v['side']<=2e-6:continue
            good=v if m==len(Q)else exact(Q[:m],j['target_width'],D,name+'_literal_delete')
            if good['side'] and B[m]-good['side']>2e-6:
                q=dict(source=j['source'],mode=j['mode'],arm=r['arm'],phase_type=source,
                   baseline=B[m],gain=(B[m]-good['side'])/math.sqrt(m),**good)
                if m not in direct or direct[m]['side']>q['side']:direct[m]=q
    W={}
    for a in ('joint','independent','outer'):
        m=[r for _,r in canonical(S)if r['arm']==a]
        W[a]=dict(highest_count=max(x['n']for x in m),best_nearby_score=max(x['best_nearby']['score_gain']for x in m))
    save(D/'receipt.json',dict(spec_sha256=sha(ROOT/'preregister.json'),scalar_sha=SIDES,source_sha=SOURCE,
         sources=keys,source_cases=len(J),paired_cases=len(S),calibration=C,mode_summary=W,
         scope='safe whole-unit strip excisions at exact fixed-width phases only; optional finite reentry; no geometry fit',
         counts_comparison=dict(joint_over_independent=sum(j['arms'][0]['n']>j['arms'][1]['n']for j in S),
                                joint_over_outer=sum(j['arms'][0]['n']>j['arms'][2]['n']for j in S),
                                joint_under_outer=sum(j['arms'][0]['n']<j['arms'][2]['n']for j in S)),
         cases=S,method_reference_geometries=cp,no_fit_reentry=T,exact_verification=verified,
         distinct_direct_improvements=list(direct.values()),sum_verified_distinct_gain=sum(x['gain']for x in direct.values()),
         precursor_gates_not_score=near))
    (D/'screening_checkpoint.json').unlink()
    print('gains',len(direct),'near',len(near),'verified',len(verified),flush=True)
if __name__=='__main__':main()
