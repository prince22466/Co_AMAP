"""Finite exact fixed-bearing signed SAT branch preflight for the n86 stressed hull."""
import argparse, heapq, itertools, json, math, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, linprog, milp
from scipy.sparse import coo_matrix
from autoresearch.common.geometry import groups,bounds
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact,wrap,gaps
from autoresearch.temp8.dotty_1.n92_collective.collective import center
from autoresearch.temp8.dotty_1.n92_lobes.topology_audit import peak
from autoresearch.temp8.dotty_1.n86_cavity.cavity import sha,save,wallout

ROOT=Path(__file__).parent
STRESS=ROOT.parent/'ultra_86_stress/stress.json'
SOURCE='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
CERT='forced_individual_1deg'
W=9.815535407
INC=9.8205354074967484
MOTION=.34
PAIR=1.8e-7
WALL=5e-7
DEF=-.001
RIDGE=( (72,75),(72,74),(23,24),(78,79) )
SIG=((0,1),(2,3),(0,3),(0,1,2,3))
GAUSS=.050
OPT_CAP=18

def family(p):
    u=abs(wrap(p[:,2]));return (u>.17).astype(int)
def half(a):
    return .5*(abs(np.cos(a))+abs(np.sin(a)))
def axes(p,i,j):
    d=p[j,:2]-p[i,:2];items=[];s=.5*(1+abs(np.sin(p[i,2]-p[j,2]))+abs(np.cos(p[i,2]-p[j,2])))
    for ix,q,sign in itertools.product((i,j),range(2),(1,-1)):
        a=p[ix,2]+q*np.pi/2
        n=sign*np.r_[np.cos(a),np.sin(a)]
        if any(o[0]@n>1-2e-10 for o in items):continue
        items.append((n,float(s),float(n@d-s),ix,q,sign))
    return sorted(items,key=lambda k:(-k[2],k[3],k[4],-k[5]))
def nearby(p):
    M={};D=math.sqrt(2.)*(1+2*MOTION)+1e-6
    for i,j in itertools.combinations(range(len(p)),2):
        if np.linalg.norm(p[j,:2]-p[i,:2])>D:continue
        M[i,j]=axes(p,i,j)
    return M
def alt(E):
    main=E[0]
    return next(e for e in E[1:]if abs(main[0]@e[0])<.985)
def packtag(v):
    u,h,s,own,q,z=v
    return dict(unit_normal=u.tolist(),support=h,initial_SAT_slack=s,owner=own,axis=q,sign=z)
def metadata(p,q,seen,E):
    i,j=q
    t=family(p)
    typ=sorted((int(t[i]),int(t[j])))
    a,b=E[0],alt(E)
    aim=sorted((int(t[a[3]]),int(t[b[3]])))
    return np.r_[typ,aim,abs(a[0]@b[0]),b[2],np.linalg.norm(p[j,:2]-p[i,:2]),
                 np.sum(np.isin([i,j],seen)),np.mean(np.max(abs(p[[i,j],:2]),axis=1))]
def decoys(p,E,stress,labels):
    ref=[metadata(p,k,labels,E[k])for k in RIDGE]
    pool=[k for k,O in E.items() if k not in stress and len(set(k)&set(labels))<2
          and -.006<=O[0][2]<=.028 and alt(O)[2]>=-.40]
    V=np.asarray([metadata(p,k,labels,E[k])for k in pool])
    C=np.abs(V[None,:,:]-np.asarray(ref)[:,None,:])@np.array([3,3,1.3,1.3,.3,5.,.65,0.,.14])
    ii,jj=linear_sum_assignment(C)
    ans=tuple(pool[j]for i,j in zip(ii,jj))
    return ans,[dict(edge=k,target=RIDGE[i],feature=V[j].tolist(),target_feature=ref[i].tolist(),
                      weighted_mismatch=float(C[i,j]))for i,j,k in zip(ii,jj,ans)]
def extra(p,E,selected,keep,stress):
    # A companion shell receives only old + distinct geometrically nearby true branches.
    # This can route additional contact changes, not merely drop stress inequalities.
    seed={i for k in selected for i in k}
    cand=[]
    for k,A in E.items():
        i,j=k
        if not keep[i]or not keep[j]or k in selected or not seed.intersection(k):continue
        v=alt(A)
        if v[2]<-.48 or A[0][2]>.26:continue
        score=-v[2]+.32*max(0.,A[0][2])+.055*(k in stress)
        cand.append((score,k))
    return set(k for _,k in heapq.nsmallest(OPT_CAP,cand))
def removed_label(p,E,event,labels):
    aim=p[list({i for k in event for i in k}),:2].mean(0)
    out=[j for j in range(len(p))if j not in labels
         and j not in {i for k in event for i in k}]
    # balanced factual pressure reduction: one closest outside stress, but not a selected contact endpoint.
    return int(min(out,key=lambda j:(np.linalg.norm(p[j,:2]-aim)+.10*(family(p)[j]==0),j)))
def physical(p,Q,skip,selected,E):
    keep=np.ones(len(p),bool)
    if skip is not None:keep[int(skip)]=False
    B=Q[keep];G=wallout(B)
    e,g=gaps(B)
    oldnew=[]
    for key in selected:
        i,j=key;a,b=E[key][0],alt(E[key]);r=Q[j,:2]-Q[i,:2]
        s0=float(r@a[0]-a[1]);s1=float(r@b[0]-b[1])
        oldnew.append(dict(edge=key,physical_old_signed_slack=s0,physical_new_signed_slack=s1,
                   relative_center_change=float(np.linalg.norm(r-(p[j,:2]-p[i,:2]))),
                   physically_switches=s0<=DEF+5e-8 and s1>=-1.6e-8,
                   previous=packtag(a),alternate=packtag(b)))
    return dict(n=len(B),actual_bbox=float(max(np.asarray(bounds(B)[2:])-np.asarray(bounds(B)[:2]))),
         maximum_wall_excess=float(max(0.,max(G))),peak_physical_penetration=float(max(0.,max(g))),
         old_new=oldnew,number_physical_switches=sum(k['physically_switches']for k in oldnew),
         moved_true_centers_over_0p05=int(np.count_nonzero(np.linalg.norm(Q[keep,:2]-p[keep,:2],axis=1)>.05)),
         chord_peak=[peak(B,i)['explicit_polygon_load']for i in (0,1)])
def solve(p,E,stress,selected,skip,width,branch):
    """No side or nonlinear optimization. Each candidate is a signed whole polygon feasibility system."""
    keep=np.ones(len(p),bool)
    if skip is not None:keep[skip]=False
    lo=np.maximum(p[:,:2]-MOTION,half(p[:,2])[:,None]-width/2+WALL)
    hi=np.minimum(p[:,:2]+MOTION,width/2-half(p[:,2])[:,None]-WALL)
    N=2*len(p)
    E1=extra(p,E,selected,keep,stress)if branch else set()
    rows=[];clo=[];chi=[];bin_count=0;selected_count=0;meta=[]
    def add(inds,rhs,why,low=-np.inf):
        rows.append(inds);clo.append(low);chi.append(rhs);meta.append(why)
    def linear(i,j,u):return {2*i:-u[0],2*i+1:-u[1],2*j:u[0],2*j+1:u[1]}
    def LBound(a):
        return sum(x*(lo.ravel()[k] if x>0 else hi.ravel()[k])for k,x in a.items())
    def UBound(a):
        return sum(x*(hi.ravel()[k] if x>0 else lo.ravel()[k])for k,x in a.items())
    for k,A in E.items():
        i,j=k
        if not keep[i]or not keep[j]:continue
        old=A[0];B=linear(i,j,old[0])
        if k in selected:
            v=alt(A);V=linear(i,j,v[0])
            add(B,old[1]+DEF-4e-8,('inactive_old',k))
            add({j:-t for j,t in V.items()},-v[1]-PAIR,('explicit_alternative',k))
            selected_count+=1
            continue
        if LBound(B)>=old[1]+PAIR:continue
        options=[(B,old[1])]
        if k in E1:
            for a in A[1:]:
                v=linear(i,j,a[0])
                if a[2]<-.54 or UBound(v)<a[1]+PAIR:continue
                options.append((v,a[1]))
                if len(options)>=3:break
        if len(options)==1:
            add({j:-t for j,t in B.items()},-old[1]-PAIR,('background',k))
        else:
            c=[]
            for v,h in options:
                z=N+bin_count;bin_count+=1
                c.append(z)
                m=max(1e-7,h+PAIR-LBound(v))+1e-8
                add({**{j:-t for j,t in v.items()},z:m},m-h-PAIR,('disjunction',k))
            add({j:1. for j in c},np.inf,('some_face',k),low=1.)
    assert selected_count==len(selected)
    I,J,V=[],[],[]
    for i,d in enumerate(rows):
        for j,c in d.items():
            I.append(i);J.append(j);V.append(c)
    A=coo_matrix((V,(I,J)),shape=(len(rows),N+bin_count)).tocsc()
    rec=dict(rigorous_pairs=len(E),rows=len(rows),optional_companions=len(E1),binary_branches=bin_count)
    c=np.zeros(N+bin_count)
    cl=np.asarray(clo);cu=np.asarray(chi)
    LP=milp(c,integrality=np.r_[np.zeros(N,dtype=int),np.ones(bin_count,dtype=int)],
            bounds=Bounds(np.r_[lo.ravel(),np.zeros(bin_count)],np.r_[hi.ravel(),np.ones(bin_count)]),
            constraints=LinearConstraint(A,cl,cu),
            options={'time_limit':1.20,'node_limit':128,'threads':1,'mip_rel_gap':0.})
    rec['solver_status']=int(LP.status)
    rec['solver_message']=str(LP.message)
    rec['has_primal']=LP.x is not None
    if hasattr(LP,'mip_node_count'):rec['nodes']=LP.mip_node_count
    if LP.x is None:
        return rec,None
    Q=p.copy();Q[:,:2]=LP.x[:N].reshape(-1,2)
    rec['physical']=physical(p,Q,skip,selected,E)
    ok=rec['physical']['peak_physical_penetration']<=1.5e-8 and rec['physical']['actual_bbox']<=width+3e-8
    rec['positive_before_serialization']=bool(ok and rec['physical']['number_physical_switches']==len(selected))
    return rec,Q if rec['positive_before_serialization']else None
def near_limit(p,E,selected,skip,width):
    # Explicitly not a packing: project event directions exactly, find smallest common old-background SAT deficit.
    n=len(p);k=2*n
    lo=np.maximum(p[:,:2]-MOTION,half(p[:,2])[:,None]-width/2+WALL)
    hi=np.minimum(p[:,:2]+MOTION,width/2-half(p[:,2])[:,None]-WALL)
    I=[];J=[];V=[];B=[];tag=[]
    def add(i,j,x,h,soft):
        s=len(B);I.extend([s]*4);J.extend([2*i,2*i+1,2*j,2*j+1])
        V.extend([-x[0],-x[1],x[0],x[1]])
        if soft:I.append(s);J.append(k);V.append(-1.)
        B.append(h);tag.append((i,j,soft))
    for (i,j),A in E.items():
        if skip in (i,j):continue
        old=A[0]
        if (i,j)in selected:
            a=alt(A)
            add(i,j,old[0],old[1]+DEF-4e-8,False)
            add(i,j,-a[0],-a[1]-PAIR,False)
        else:
            add(i,j,-old[0],-old[1]-PAIR,True)
    R=coo_matrix((V,(I,J)),shape=(len(B),k+1)).tocsc()
    c=np.zeros(k+1);c[k]=1
    s=linprog(c,A_ub=R,b_ub=B,bounds=[*zip(lo.ravel(),hi.ravel()),(0,None)],
              method='highs',options={'time_limit':1.,'threads':1})
    if not s.success:return dict(old_background_proxy_status=int(s.status))
    Y=p.copy();Y[:,:2]=s.x[:k].reshape(-1,2);dx=R@s.x-np.asarray(B)
    dual=s.ineqlin.marginals
    upper=[dict(pair=[i,j],weight=float(-m))for (i,j,t),m in zip(tag,dual)if t and m<-.005]
    return dict(smallest_common_old_background_deficit=float(s.x[k]),physical_violations_only_not_a_witness=physical(p,Y,skip,selected,E),
                high_weight_background_features=upper,max_lp_residual=float(max(dx)))

def run(j):
    case,arm,kind,p,E,S,event,omit,L,flex=j
    t,Q=solve(p,E,S,event,omit,L,flex)
    t.update(case=case,arm=arm,topology_mode=kind,nominal_width=L,event=event,omitted_nonstress=omit)
    if Q is None and kind=='material_shell':
        t['diagnostic_relaxation']=near_limit(p,E,event,omit,L)
    return t,Q

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("out",type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    assert sha(z.baseline)==SOURCE
    cert=json.loads(STRESS.read_text());C=cert['cases'][CERT]
    assert cert['baseline_sha']==SOURCE and C['bound']>W
    labels=tuple(C['stress_labels'])
    S={tuple(t[1:3])for t,w in C['stress']if t[0]!='wall'}
    p0=next(r for n,r in groups(z.baseline)if n==86)
    p=center(np.asarray(p0,float));p[:,2]=wrap(p[:,2])
    E=nearby(p);assert all(k in S for k in RIDGE)
    d,wire=decoys(p,E,S,labels)
    J=[]
    # source calibration + an explicitly impossible unchanged-face material reference
    J.extend(((-1,'untouched','warm',p,E,S,(),None,INC+.00010,False),
              (-1,'untouched','material_fixed',p,E,S,(),None,W,False)))
    assignment=[]
    for c,A in enumerate(SIG):
        target=tuple(RIDGE[i]for i in A)
        match=tuple(d[i]for i in A)
        removed=removed_label(p,E,(*target,*match),labels)
        for arm,event in (('stress',target),('decoy',match)):
            assert removed not in labels and all(removed not in x for x in event)
            assignment.append(dict(case=c,arm=arm,event=event,dropped_label_if_any=removed))
            for omit in (None,removed):
                J.append((c,arm,'material_shell',p,E,S,event,omit,W,True))
                if omit is None:J.append((c,arm,'material_fixed',p,E,S,event,omit,W,False))
            J.append((c,arm,'wider_shell_control',p,E,S,event,None,W+GAUSS,True))
    found=[];results=[]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected')
        with ProcessPoolExecutor(max_workers=2)as pool:
            for ix,(t,Q) in enumerate(pool.map(run,J)):
                if Q is not None:
                    if t['omitted_nonstress']is not None:Q=np.delete(Q,t['omitted_nonstress'],axis=0)
                    name=f"case{ix:02d}_{t['arm']}_{t['topology_mode']}"
                    q=exact(Q+np.r_[W/2,W/2,0.],W,D,name)
                    t['exact']=q
                    if q['side'] and q['side']<=W and len(Q)>=85 and t['physical']['number_physical_switches']>=2:
                        found.append(q)
                r=t.get('diagnostic_relaxation',{}).get('smallest_common_old_background_deficit')
                print(ix,t['arm'],t['topology_mode'],t['omitted_nonstress'],t['solver_status'],r,t.get('exact',{}).get('side'),flush=True)
                results.append(t)
    save(D/'receipt.json',dict(spec_sha256=sha(ROOT/'preregister.json'),source_sha=SOURCE,source_original_routes=routes(86,p0),
         stress_certificate_sha=sha(STRESS),stress_labels=labels,certificate_pairs=sorted(S),
         registrations=assignment,matching=wire,results=results,material_passes=found,
         ran_nonlinear_fitter=False))
if __name__=='__main__':main()
