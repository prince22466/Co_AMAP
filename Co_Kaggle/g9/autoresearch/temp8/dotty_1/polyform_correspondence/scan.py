"""Static D4 and continuous-alpha protected polyform correspondence in owned S13."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import math,json
import numpy as np
from scipy.spatial import cKDTree
from autoresearch.common.geometry import groups,bounds,grid_side,save_candidates
from autoresearch.common.score_official import load_sides,file_hash
from autoresearch.temp8.dotty_1.n318_campaign.projection import PIN,SIDES
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,wrap
from autoresearch.temp8.dotty_1.ultra_polyform.transfer import stencil,correspondence
from autoresearch.temp8.dotty_1.ultra_318.strike import verts,sat_pairs
from autoresearch.temp8.dotty_1.contact_pair_gate.screen import PARK
from .phase import batch

CENTER=.105
BEARING=.045
ANGSTRICT=2e-7
STRICT=2e-7
PAD=(1.-1e-8,1.+2e-6)
INTERIOR=.025
A=np.array([1.5,2.5])
# One fixed center anchors orientation/translation; all remaining unshifted
# centers are constant as alpha varies. The six shifted entries include a
# protected post (first) and all five old U5 seats.
h,a,b,p,q,e=stencil(.5)
FIX=np.array([*h[:-1],*a,*e],float)
SHIFT=np.array([h[-1],*b],float)-[.5,0.]
NEW=np.array([*p,*q],float)
ANCHOR=int(np.where(np.all(FIX==A,axis=1))[0][0])
# Scan all 8 upper 4x2 units before the protected collar.
CORE=[j for j in range(8)if j!=ANCHOR]
RING=list(range(8,len(FIX)))
ANGS=np.arange(4)*np.pi/2
MIN_PITCH=.980
MAX_PITCH=1.020
PER_DEST_KEEP=3
DEST_PARK=PARK|{264,285,298,299}
PHASE={
    'open':(np.nextafter(0.,1.),np.nextafter(1.,0.),None,None,None),
    'robust':(INTERIOR,1.-INTERIOR,None,None,None),
    'genuine':(INTERIOR,1.-INTERIOR,.008,None,None),
    'strict':(np.nextafter(0.,1.),np.nextafter(1.,0.),5e-8,(STRICT,ANGSTRICT),PAD)}

def wrapped(x):return wrap(x)
def gate(q,x,y,u,v,s):
    R=(q-x)/s[:,None]
    return np.maximum(abs(np.einsum('ij,ij->i',R,u)),abs(np.einsum('ij,ij->i',R,v)))

def match_fixed(P,T,mode,s,ids,u,v,th):
    if not len(ids):return None
    d=FIX-A
    errs=np.zeros(len(ids));ang=np.zeros(len(ids))
    pairs=np.full((len(ids),len(FIX)),-1,dtype=np.int32);pairs[:,ANCHOR]=ids
    levels=[len(ids)]
    for j in (*CORE,*RING):
        if not len(ids):break
        where=P[ids,:2]+s[:,None]*(d[j,0]*u+d[j,1]*v)
        dd,i=T.query(where)
        er=gate(P[i,:2],where,d[j,0],u,v,s)
        av=abs(wrapped(P[i,2]-th))
        okay=(er<=CENTER)&(av<=BEARING)
        errs=np.maximum(errs,np.maximum(er,0.))[okay]
        ang=np.maximum(ang,av)[okay]
        pairs[:,j]=i;pairs=pairs[okay]
        ids,u,v,th,s=ids[okay],u[okay],v[okay],th[okay],s[okay]
        levels.append(len(ids))
    if not len(ids):return levels,[]
    return levels,list(zip(ids,u,v,th,s,errs,ang,pairs))

def transform_options(P,T):
    n=len(P)
    for k in range(4):
        t=P[:,2]+ANGS[k]
        E=np.c_[np.cos(t),np.sin(t)]
        ep=np.c_[-E[:,1],E[:,0]]
        for sign in (-1,1):
            u0=E*sign;v0=ep
            ids=np.arange(n)
            yield (k,sign,'bearing'),np.ones(n),ids,u0,v0,t
            q=P[:,:2]+u0
            d,j=T.query(q)
            U=P[j,:2]-P[:,:2];s=np.linalg.norm(U,axis=1)
            take=(s>=MIN_PITCH)&(s<=MAX_PITCH)&(d<=.12)
            if not np.any(take):continue
            u=U[take]/s[take,None]
            th=np.arctan2(u[:,1]*sign,u[:,0]*sign)
            diff=abs(wrapped(th-t[take]))
            y=diff<=BEARING
            if not np.any(y):continue
            u=u[y];v=sign*np.c_[-u[:,1],u[:,0]]
            yield (k,sign,'postpair'),s[take][y],ids[take][y],u,v,th[y]

def tile_options(P,T,frame):
    ix,u,v,t,s,fc,fa,old=frame
    p=P[ix,:2];Z=(SHIFT-A)
    B=p[None,:]+s*((Z[:,0]+.5)[:,None]*u+Z[:,1,None]*v)
    H=math.hypot(.5+CENTER,CENTER)*s+1e-10
    lists=T.query_ball_point(B,H)
    R=[]
    for j,I in enumerate(lists):
        I=np.array(I,dtype=int)
        if not len(I):return None
        r=(P[I,:2]-p)/s
        x=r@u-Z[j,0];y=np.abs(r@v-Z[j,1]);a=abs(wrapped(P[I,2]-t))
        g=(y<=CENTER)&(a<=BEARING)&(x>=-CENTER)&(x<=1+CENTER)
        if not g.any():return None
        R.append((I[g],x[g],y[g],a[g]))
    return R

def alpha_fit(groups,frame,guard):
    lo,hi=guard
    # For each fixed assignment the optimum of the horizontal max error
    # is the midpoint between its two extreme measured shifts, clipped to
    # the permitted interval. Sweep every such breakpoint; alpha never
    # samples a coarse phase lattice.
    z=np.concatenate([x[1]for x in groups])
    a,b=np.triu_indices(len(z))
    t=np.unique(np.clip(np.r_[lo,hi,z,.5*(z[a]+z[b])],lo,hi))
    far=[];match=[];angs=[];x0=[]
    for ids,x,y,g in groups:
        r=np.maximum(abs(t[:,None]-x[None,:]),y[None,:])
        # Ties choose the angularly closer pose; no bearing is moved.
        j=np.argmin(r+1e-12*g[None,:],axis=1)
        far.append(r[np.arange(len(t)),j]);match.append(ids[j]);angs.append(g[j]);x0.append(x[j])
    r=np.stack(far).max(axis=0)
    angles=np.maximum(frame[6],np.stack(angs).max(axis=0))
    k=int(np.argmin(r+1e-10*angles));M=max(float(r[k]),float(frame[5]))
    if M>CENTER:return None
    take=[int(a[k])for a in match]
    if len(set(take+frame[7].tolist()))!=34:return None
    return dict(alpha=float(t[k]),max_center_component_residual=M*frame[4],max_shifted_center_component_residual=float(r[k])*frame[4],
        max_fixed_center_component_residual=float(frame[5])*frame[4],max_bearing_mismatch=float(angles[k]),
        old_shifted_ids=take,actual_shifted_post_alpha=float(x0[0][k]),all_measured_alpha=[float(x[k])for x in x0])

def origin(frame,P):
    i,u,v,t,s,*_=frame
    return P[i,:2]-s*(A[0]*u+A[1]*v)
def packdata(row,frame,mode,P):
    i,u,v,t,s,f,a,h=frame
    return dict(**row,anchor=int(i),bearing=float(t),pitch=float(s),translated_origin=origin(frame,P).tolist(),
        reflected=mode[1]==-1,anchor_frame=mode[2],quarter_turn=mode[0],old_fixed_ids=h.astype(int).tolist(),
        _uv=(u,v))
def static(P,row):
    p=np.asarray(row['translated_origin'])
    u,v=row['_uv']
    t=row['bearing'];s=row['pitch']
    T=np.c_[p+s*(NEW[:,0,None]*u+NEW[:,1,None]*v),np.full(10,t)]
    keep=set(row['old_fixed_ids'][4:8]+row['old_shifted_ids'][1:])
    frozen=[i for i in range(len(P))if i not in keep]
    B=np.r_[T,P[frozen]]
    V=verts(P).reshape((-1,2));Q=verts(T).reshape((-1,2))
    enclosed=bool(np.all(Q.min(0)>V.min(0)+1e-10) and np.all(Q.max(0)<V.max(0)-1e-10))
    near=cKDTree(T[:,:2]).query_ball_tree(cKDTree(B[:,:2]),math.sqrt(2)+1e-7)
    K=[(i,j)for i,rs in enumerate(near)for j in rs if i!=j]
    gap=1.0;block=0;worst=None
    if K:
        i,j=np.array(K,dtype=int).T
        z=sat_pairs(T,B,i,j)
        k=int(np.argmin(z));gap=float(z[k]);block=int((z<-1e-8).sum());worst=[int(i[k]), (int(frozen[j[k]-10])if j[k]>=10 else None)]
    return dict(zero_snap_recut_inside_original_extrema=enclosed,
        recombination_minimum_true_SAT_margin=gap,retained_overlap_pair_count=block,most_penetrating_pair=worst,
        protected_count=25,kept_original_count=len(frozen),proposed_count=len(P)+1),T,frozen

def static_rank(x):
    return (x['max_center_component_residual'],x['max_bearing_mismatch'],-x.get('nominal_exact_side_gain',0.))
def clean(x):return {k:v for k,v in x.items()if k!='_uv'}
def disk_bounds(P,T,rows):
    # All unit squares contain their radius-.5 disk. If a proposed center
    # is closer than one to an actually retained center, the deficit is
    # a necessary displacement (one-sided; rotations cannot fix it).
    if not rows:return dict(count=0,under_002=0,under_005=0,max_min_distance=None),[]
    v=[]
    for segment in range(0,len(rows),512):
        Z=rows[segment:segment+512];o=np.array([x['translated_origin']for x in Z])
        s=np.array([x['pitch']for x in Z]);U=np.array([x['_uv'][0]for x in Z]);V=np.array([x['_uv'][1]for x in Z])
        C=o[:,None,:]+s[:,None,None]*(NEW[None,:,0,None]*U[:,None,:]+NEW[None,:,1,None]*V[:,None,:])
        d,i=T.query(C.reshape((-1,2)),k=10)
        d,i=[x.reshape((-1,10,10))for x in (d,i)]
        omit=np.array([x['old_fixed_ids'][4:8]+x['old_shifted_ids'][1:]for x in Z],dtype=int)
        no=(i[:,:,:,None]==omit[:,None,None,:]).any(axis=3)
        f=np.where(no,np.inf,d)
        j=f.reshape((len(Z),-1)).argmin(axis=1)
        for k,r in enumerate(Z):
            a,b=j[k]//10,j[k]%10;q=float(f[k,a,b]);v.append(q)
            r['max_obstructing_center_dist']=q
            r['center_travel_lower_if_exterior_held']=max(0.,1.-q)
            r['lower_bound_blocking_pair']=[int(a),int(i[k,a,b])]
    return dict(count=len(v),under_002=int(np.count_nonzero(np.array(v)>=.98)),
                under_005=int(np.count_nonzero(np.array(v)>=.95)),max_min_distance=max(v)),sorted(rows,key=lambda x:(-x['max_obstructing_center_dist'],x['max_center_component_residual']))[:3]

def work(task):
    n,raw,ref,hi=task;P=np.array(raw,float);T=cKDTree(P[:,:2])
    cnt=np.zeros(28,dtype=np.int64)
    B={m:[] for m in PHASE}
    m=0
    for mode,s,idx,u,v,t in transform_options(P,T):
        res=match_fixed(P,T,mode,s,idx,u,v,t)
        if res is None:continue
        L,F=res;cnt[:len(L)]+=L
        if not F:continue
        mc,Q=batch(P,T,F,SHIFT,A,CENTER,BEARING,PHASE);m+=mc
        for key,R in Q.items():
            for i,x in R:
                a=F[i]
                if len(set(x['old_shifted_ids']+a[7].tolist()))==34:
                    B[key].append(packdata(x,a,mode,P))
    endpoint,bounds,genuine,strict=[B[x]for x in ('open','robust','genuine','strict')]
    def add(rows,k):
        R=sorted(rows,key=static_rank)[:k]
        for r in R:r.update(static(P,r)[0])
        return R
    disc,max_refs=disk_bounds(P,T,genuine)
    r=dict(source_n=n,target_n=n+1,source_side=ref,target_side=hi,baseline_saving_if_real=(hi-ref)/math.sqrt(n+1),
        fixed_cascade_counts=cnt.tolist(),shift_group_eligible=m,
        open_alpha_hypotheses=len(endpoint),interior_robust_hypotheses=len(bounds),
        strict_measured_interior_matches=len(strict),direct_measured_fractional_near_count=len(genuine),
        open_best=add(endpoint,PER_DEST_KEEP),interior_best=add(bounds,PER_DEST_KEEP),
        strict_sample=add(strict,len(strict)),fractional_best=add(genuine,PER_DEST_KEEP),
        feasible_small_relaxation_obstructions=disc,least_blocked_fractional=add(max_refs,len(max_refs)))
    return r
def grader(n,raw,row,D,label):
    P=np.asarray(raw,float)
    U,A,K=static(P,row);W=max(bounds(P)[2]-bounds(P)[0],bounds(P)[3]-bounds(P)[1])
    if not U['zero_snap_recut_inside_original_extrema']or U['recombination_minimum_true_SAT_margin']<-1e-8:
        return dict(static=U,four_route=None,one_row_preserve='rejected by actual guarded geometry')
    R=[raw[j]for j in K]+[tuple(format(v,'.17g')for v in x)for x in A]
    out=routes(n+1,R);side=max(float(z['side'])for z in out.values())if all(z['side']for z in out.values())else None
    if side is not None:
        p=D/f'{label}_{n+1}.csv';save_candidates(p,{n+1:R})
    return dict(static=U,four_route=out,side=side,upstream_side=W)

def control(P,Q,D):
    r=work((34,P,6.0000015,6.))
    assert r['strict_measured_interior_matches']>0
    rs=[]
    for z in r['strict_sample']:
        v=grader(34,P,z,D,'historical_control_recut')
        if v.get('side')is not None:rs.append(v);break
    assert rs and len(rs)==1
    old,new=routes(34,P),routes(35,Q)
    assert all(v['side']for v in (*old.values(),*new.values()))
    assert P[:25]==Q[:25]
    # independent synthetic: arbitrary measured bearing, reflection and
    # irrational-like interior alpha (not any scanner gridpoint).
    r0=.3799;s=1.+3e-7
    u=np.array([math.cos(r0),math.sin(r0)]);v=np.array([-u[1],u[0]])
    h,a,b,p,q,e=stencil(.25912143)
    X=np.asarray(h+e+a+b,float)
    Y=np.c_[s*(-X[:,0,None]*u+X[:,1,None]*v)+[11.,10.],np.full(len(X),r0)]
    Z=[tuple(repr(float(t))for t in y)for y in Y]
    w=work((34,Z,6.5,6.))
    strict=[m for m in w['strict_sample']if m['reflected'] and abs(m['actual_shifted_post_alpha']-.25912143)<1e-7]
    assert strict
    p=grader(34,Z,strict[0],D,'reflected_control_recut')
    assert all(x['side']for x in routes(34,Z).values()) and p.get('side') is not None
    # Explicit collar stress: fill the union's two nominal endpoint holes
    # to show a close near-alpha-endpoint grid does not certify recut.
    allgrid=np.array([[x+.5,y+.5,0.]for x,y in product(range(6),repeat=2)],float)
    g=work((36,allgrid,6.,6.))
    assert g['open_alpha_hypotheses']>0 and g['strict_measured_interior_matches']==0
    return dict(unchanged_34_source=old,verified_reference_35=new,identical_protected_rows=25,
        independently_detected=clean(r['strict_sample'][0]),independently_static_rebuilt_35=rs[0],
        rotated_reflected_find=clean(strict[0]),rotated_reflected_35=p,
        endpoint_full_grid_negative=dict(open_alpha_matches=g['open_alpha_hypotheses'],strict_interior=g['strict_measured_interior_matches'],
          test=static(allgrid,g['open_best'][0])[0]))

def main():
    a=ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("sides",type=Path);a.add_argument("polyform",type=Path);a.add_argument("out",type=Path);args=a.parse_args();D=args.out
    D.mkdir(parents=True,exist_ok=True)
    assert file_hash(args.baseline)==PIN and file_hash(args.sides)==SIDES
    base=load_sides(args.sides)
    raw={}
    for n,r in groups(args.baseline):
        if n<34 or n+1 in DEST_PARK or n>=1000 or n in (175,274):continue
        ref=float(base[n]);v=float(base[n+1]or grid_side(n+1))
        if v-ref<=1e-9:continue
        raw[n]=r
    Z={k:list(groups(next((args.polyform/'controls'/k).glob('*.csv'))))[0][1] for k in ('unchanged','recut')}
    c=control(Z['unchanged'],Z['recut'],D)
    config=dict(only_owned_S13=True,excluded_destination_counts=sorted(DEST_PARK),source_active_exclusions=[175,274],
       require_intact_25_protected_and_9_old=True,witness_spacing_guard=PAD,geometric_center_guard=CENTER,geometric_bearing_guard=BEARING,
       strict_center_guard=STRICT,strict_bearing_guard=ANGSTRICT,real_measured_post_phase_not_grid_endpoints=True,
       near_measured_alpha_floor=INTERIOR,phase_minimax='all measured matching assignments, exact clipped midpoint of extreme horizontal residual for each; no sampling in alpha',
       membership='anchor bearing plus all quarter turns, both parities; alternative bearing/pitch from exact center-vector of second unshifted post. Exact correspondence covered; near anchor ranks are not global over uncertain registration.',
       actual_recut='literal formula near-zero error geometry, actual protected poses never snapped or fitted',number_workers=2)
    (D/'preregister.json').write_text(json.dumps(config,indent=2)+'\n')
    with ProcessPoolExecutor(max_workers=2)as pool:
        C=list(pool.map(work,[(n,r,float(base[n]),float(base[n+1]or grid_side(n+1)))for n,r in raw.items()]))
    checks=[]
    for a in C:
        n=a['source_n']
        for i,v in enumerate(a['strict_sample']):
            r=grader(n,raw[n],v,D,f'static_source{n}_{i}')
            if r.get('side')is not None:
                r['score_gain_at_destination']=(a['target_side']-r['side'])/math.sqrt(n+1)
            checks.append(dict(n=n,alpha=v['alpha'],actual_shifted_post_alpha=v['actual_shifted_post_alpha'],
                center_residual=v['max_center_component_residual'],nominal_score_gain=a['baseline_saving_if_real'],**r))
    def listmode(k):
        V=[]
        for a in C:
            for z in a[k]:
                V.append(dict(source=a['source_n'],destination=a['target_n'],nominal_exact_side_gain=a['baseline_saving_if_real'],**clean(z)))
        return sorted(V,key=static_rank)[:25]
    disk_samples=[]
    for a in C:
        for x in a['least_blocked_fractional']:
            disk_samples.append(dict(source=a['source_n'],destination=a['target_n'],nominal_exact_side_gain=a['baseline_saving_if_real'],**clean(x)))
    disk_samples.sort(key=lambda z:z['center_travel_lower_if_exterior_held'])
    disc=dict(number=sum(x['feasible_small_relaxation_obstructions']['count']for x in C),
        survives_necessary_002_bound=sum(x['feasible_small_relaxation_obstructions']['under_002']for x in C),
        survives_necessary_005_bound=sum(x['feasible_small_relaxation_obstructions']['under_005']for x in C),
        smallest_proven_move_lower_bound_among_samples=min((r['center_travel_lower_if_exterior_held']for r in disk_samples),default=None),
        least_blocked_examples=disk_samples[:20])
    data=dict(spec=config,control_34_to_35=c,sources=len(C),source_rows=sum(len(v)for v in raw.values()),
        accumulated_fixed_cascade=np.sum(np.array([x['fixed_cascade_counts']for x in C]),axis=0).astype(int).tolist(),
        open_alpha_count=sum(c['open_alpha_hypotheses']for c in C),interior_robust_count=sum(c['interior_robust_hypotheses']for c in C),
        strict_count=sum(c['strict_measured_interior_matches']for c in C),
        direct_measured_fractional_near_count=sum(c['direct_measured_fractional_near_count']for c in C),
        closest_open_measured_frames=listmode('open_best'),closest_robust_measured_frames=listmode('interior_best'),
        closest_actually_fractional_frames=listmode('fractional_best'),
        best_hypothetical_destination_ranking=sorted([dict(n=x['source_n'],target=x['target_n'],nominal_score_gain=x['baseline_saving_if_real'])for x in C],
             key=lambda x:-x['nominal_score_gain'])[:12],actual_static_attempts=checks,
        count_actual_four_route_winners=sum((r.get('side') is not None and r.get('score_gain_at_destination',0)>0)for r in checks),
        array_of_frozen_exterior_disk_obstructions=disc)
    (D/'receipt.json').write_text(json.dumps(data,indent=2)+'\n')
    print({k:data[k]for k in ('sources','source_rows','accumulated_fixed_cascade','open_alpha_count','interior_robust_count','strict_count','direct_measured_fractional_near_count')},flush=True)
    for k in ('closest_open_measured_frames','closest_robust_measured_frames','closest_actually_fractional_frames'):
        print(k,[(x['source'],x['destination'],x['alpha'],x['actual_shifted_post_alpha'],x['max_center_component_residual'],x['recombination_minimum_true_SAT_margin'])for x in data[k][:10]],flush=True)
if __name__=='__main__':main()
