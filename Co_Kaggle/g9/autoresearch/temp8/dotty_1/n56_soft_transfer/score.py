"""Restored full n56 score frontier only; no donor or target pose inputs."""
import argparse,hashlib,json,math,statistics
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from autoresearch.temp8.dotty_1.n115_material_transport.transport import exact,wrap
from autoresearch.temp8.dotty_1.vacancy_relax import repair_uniform
from autoresearch.temp8.dotty_1.contact_branches.branches import Branch,centered,edges
from autoresearch.temp8.dotty_1.n92_lobes.topology_audit import peak
from autoresearch.temp8.dotty_1.n86_cavity.cavity import save,sha
from autoresearch.temp8.dotty_1.n56_soft_transfer.native import ROOT,ARMS,BASE,CAP,SEEDS
N=56
MATERIAL=7.99995
CHECKS=115000*N*(N-1)//2
THIRD=''
def load(C):
    R={};Q={}
    for path in sorted(C.glob('chunk*.txt')):
        for l in path.read_text().splitlines():
            p=l.split()
            if p[0]=='RUN':
                s=int(p[1]);m=ARMS[int(p[2])];R[s,m]=[];a=R[s,m];Q[s,m]=int(p[3])
            else:
                assert p[0]=='STEP'
                a.append((int(p[1]),float(p[2]),float(p[3]),float(p[4]),np.asarray(p[5:],float).reshape(N,3)))
    seeds=sorted({s for s,m in R})
    assert seeds==list(range(len(seeds))) and len(seeds)%4==0 and set(R)=={(s,m)for s in seeds for m in ARMS}
    assert all(len(r)==7 for r in R.values())
    for i in seeds:
        for m in ARMS[1:]:
            assert np.array_equal(R[i,'rounded'][0][-1],R[i,m][0][-1])
    return R,Q,seeds
def contact(P):
    I,J,V,_,_=edges(P)
    D=np.linalg.norm(P[I,:2]-P[J,:2],axis=1)
    g=V.max(1)
    return {(int(i),int(j))for i,j,h,z in zip(I,J,g,D)if h<=.055 and z<1.46}
def neighbors(P):
    X=P[:,:2]
    d=np.linalg.norm(X[:,None,:]-X[None,:,:],axis=2)
    return {tuple(sorted((i,int(j))))for i in range(N)for j in np.argsort(d[i],kind='stable')[1:3]}
def graph(P):
    H=contact(P);D=np.bincount([v for e in H for v in e],minlength=N)
    g=edges(P)[2];a=abs(wrap(P[:,2]))
    peak=max(0.,-float(g.max(1).min()))
    return dict(hard_reference_contact_edges=sorted(H),nearest_contact_edges=sorted(neighbors(P)),
          degree_histogram=np.bincount(D).tolist(),tilted_over_12deg=int(np.sum(a>math.radians(12))),
          tilted_over_25deg=int(np.sum(a>math.radians(25))),peak_true_hard_overlap=peak)
def legal(P,D,name):
    x,w=repair_uniform(P)
    assert w is not None
    r=exact(x,float(w),D,name)
    assert r['side']
    if r['side']<8.:
        print('STRICT_N56',name,r['side'],r['sha256'],flush=True)
    return r,x
def trial(s,arm,P,D):
    r,A=legal(P,D,f'{arm}_seed{s:02}_hard')
    G=graph(A)
    return dict(seed=s,seed_integer=BASE+s,start_class='disk_spaced'if s%2 else 'broad_uniform',
                arm=arm,exact=r,hard_final_graph=G), A
def fixed_trust(P,L):
    i,j,g,ds,choices=edges(P)
    xy=.095;theta=.114
    # Euclidean gap beyond this threshold cannot close inside the coordinate trust box.
    threshold=math.sqrt(2.)*(1+2*xy)+1e-8
    take=np.linalg.norm(P[j,:2]-P[i,:2],axis=1)<=threshold
    B=Branch(N,choices)
    B.i=B.i[take];B.j=B.j[take];B.o=B.o[take];B.s=B.s[take]
    B.pi=np.repeat(np.arange(len(B.i)),4)
    h=np.r_[P.ravel(),L+.001]
    rad=np.tile([xy,xy,theta],N)
    G=np.zeros_like(h);G[-1]=1.
    r=minimize(lambda x:x[-1],h,jac=lambda x:G,method='SLSQP',
                bounds=[*zip(h[:-1]-rad,h[:-1]+rad),(L-.230,L+.250)],
                constraints=[{'type':'ineq','fun':B.calc,'jac':lambda x:B.calc(x,True)}],
                options={'maxiter':100,'ftol':8e-13})
    q=r.x[:-1].reshape(N,3)
    return r,q,float(min(B.calc(r.x))),int(take.sum())
def tight(s,arm,A,D):
    P,L=centered(A)
    R,Q,e,n=fixed_trust(P,L)
    z=dict(seed=s,arm=arm,iterations=int(R.nit),status=int(R.status),true_separator_minimum=float(e),
           line_objective=float(R.fun),possible_contact_pairs=n)
    qq=None
    if e>=-1.6e-9:
        re,qq=legal(Q,D,f'{arm}_seed{s:02}_tight');z['exact']=re;z['hard_final_graph']=graph(qq)
    return z,qq
def robust_chord_core(P,a,k=8):
    # For |theta| folded into the square's first octant, a central plateau
    # contains at least a unit of material, even under independent ±.10 rad.
    t=np.minimum(np.pi/4,abs(wrap(P[:,2]))+.10)
    r=.5*(np.cos(t)-np.sin(t))
    x=P[:,a];lo=x-r;hi=x+r
    out=[]
    for z in np.sort(lo):
        I=np.flatnonzero(lo<=z+1e-12)
        if len(I)<k:continue
        L=I[np.argsort(-hi[I],kind='stable')[:k]]
        w=float(min(hi[L])-max(lo[L]))
        out.append((w,L.tolist()))
    w,L=max(out,key=lambda a:a[0])
    return dict(eight_unit_core_overlap=w,conditional_independent_xy_radius=max(0.,w/2),labels=L,max_angle_change=.10)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("out",type=Path);z=a.parse_args()
    root=z.out;C=root/'native_chunks';D=root/'final'
    D.mkdir(parents=True,exist_ok=True)
    rec,NE,seeds=load(C)
    assert seeds
    O={}
    for (s,m),st in rec.items():
        assert st[-1][:3]==(115000,0.,1.)
        assert np.all(np.isfinite(st[-1][-1]))
        r,A=trial(s,m,st[-1][-1],D);O[s,m]=(r,A)
        r['shape_free_start_sha']=hashlib.sha256(st[0][-1].tobytes()).hexdigest()
        r['shape_trace']= [dict(step=k,tau=t,gamma=g,hard_projection_only=graph(x))for k,t,g,L,x in st[1:-1]]
    exact_stats={};final={}
    for m in ARMS:
        H=[O[s,m]for s in seeds]
        H.sort(key=lambda t:(t[0]['exact']['side'],t[0]['seed']))
        polish=[]
        for r,A in H[:3]:polish.append(tight(r['seed'],m,A,D))
        best={r['seed']:(r['exact']['side'],A,r['exact']['csv'])for r,A in H}
        for v,A in polish:
            s=v['seed']
            if v.get('exact')and v['exact']['side']<best[s][0]:best[s]=(v['exact']['side'],A,v['exact']['csv'])
        eligible=[s for s,p in best.items()if p[0]<8.];preferred=[s for s,p in best.items()if p[0]<=MATERIAL]
        final[m]=best
        lids=sorted(best,key=lambda s:(best[s][0],s))[:3]
        descriptors=[]
        for s in lids:
            w,Q,p=best[s]
            descriptors.append(dict(seed=s,side=w,csv=p,chords=[peak(Q,a)for a in (0,1)],core_8=[robust_chord_core(Q,a)for a in (0,1)],
                 count_turned_over_12deg=graph(Q)['tilted_over_12deg']))
        exact_stats[m]=dict(verified_raw=len(H),best_raw=H[0][0]['exact']['side'], raw_subgrid=sum(r['exact']['side']<8. for r,A in H),
             tight_attempts=[t for t,A in polish],final_minimum=min(p[0]for p in best.values()),median_final=statistics.median(p[0]for p in best.values()),
             strict_subgrid=len(eligible),material_preferred=len(preferred),best_seed=min(best,key=lambda j:(best[j][0],j)),
             best_per_seed={s:t[0]for s,t in best.items()},seeds_subgrid=eligible,seeds_at_material=preferred,
             all_pair_tests=CHECKS*len(seeds),full_near_pair_evals=sum(NE[s,m]for s in seeds),leaders=descriptors)
        print(m,exact_stats[m]['best_raw'],exact_stats[m]['final_minimum'],len(eligible),len(preferred),flush=True)
    for s in seeds:
        for m in ARMS:
            r,A=O[s,m];st=rec[s,m]
            r['late_hard_reference_contact_changes']=len(contact(st[-3][-1])^contact(A))
            r['nearest_center_changes_vs_matched']={n:len(neighbors(A)^neighbors(O[s,n][1]))for n in ARMS if n!=m}
    paired={}
    for m in ARMS[1:]:
        A=exact_stats['rounded']['best_per_seed'];B=exact_stats[m]['best_per_seed']
        paired[m]=dict(rounded_wins=sum(A[s]<B[s]-1e-6 for s in A),ties=sum(abs(A[s]-B[s])<=1e-6 for s in A),
           rounded_loses=sum(A[s]>B[s]+1e-6 for s in A),median_control_minus_rounded=statistics.median(B[s]-A[s]for s in A))
    topo={m:dict(median_hard_contact_changes_late=statistics.median(O[s,m][0]['late_hard_reference_contact_changes']for s in seeds),
              mean_tilted_over_12deg=statistics.mean(O[s,m][0]['hard_final_graph']['tilted_over_12deg']for s in seeds),
              median_nearest_difference_vs_others={b:statistics.median(O[s,m][0]['nearest_center_changes_vs_matched'][b]for s in seeds)for b in ARMS if b!=m})
          for m in ARMS}
    by_class={m:{} for m in ARMS}
    for m in ARMS:
        for k,t in enumerate(('broad_uniform','disk_spaced')):
            b=[(s,final[m][s][0])for s in seeds if s%2==k]
            if b:by_class[m][t]=dict(seed_count=len(b),exact_best=min(v for _,v in b),strictcount=sum(v<8. for _,v in b))
    witness=[dict(arm=m,seed=s,side=final[m][s][0],csv=final[m][s][2],
                  late_hard_reference_contact_changes=O[s,m][0]['late_hard_reference_contact_changes'],
                  matched_nearest_center_changes=O[s,m][0]['nearest_center_changes_vs_matched'])
             for m in ARMS for s in exact_stats[m]['seeds_subgrid']]
    save(D/'receipt.json',dict(spec_sha=sha(ROOT/'preregister.json'),grid=8.,material_gate=MATERIAL,
         native_gradient_error=float((C/'gradient_check.txt').read_text()),completed_seed_indices=seeds,desired_seeds=SEEDS,
         fixed_native_shape_schedule='n26 control except mathematically zero-force far pairs may be skipped',
         exact_stats=exact_stats,topology=topo,paired=paired,by_initial_class=by_class,strict_witnesses=witness,
         nominal_hard_only_scored=True,started_from_archived_n55_or_n56_or_n58=False,n58_fit_attempted=False,
         arms=[r for r,A in O.values()]))
    print('strict',len(witness),'topology',topo,flush=True)
if __name__=='__main__':main()
