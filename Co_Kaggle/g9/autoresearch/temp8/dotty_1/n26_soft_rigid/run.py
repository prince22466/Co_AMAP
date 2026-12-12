"""One independent n26 long-budget calibration; checkpoints survive reconnect."""
import argparse, hashlib, json, math, statistics, subprocess, tempfile, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from autoresearch.common.geometry import bounds
from autoresearch.temp8.dotty_1.n115_material_transport.transport import exact,wrap
from autoresearch.temp8.dotty_1.vacancy_relax import repair_uniform
from autoresearch.temp8.dotty_1.contact_branches.branches import centered,edges,fit
from autoresearch.temp8.dotty_1.n86_cavity.cavity import save,sha
ROOT=Path(__file__).parent
N=26
BASE=3262501
REF=(7+3*math.sqrt(2))/2
GATE=6+.9*(REF-6)
NEAR=5.623
CAP=130.
ARMS=('rounded','hard','equal_area_growth')
PAIR_BUDGET=115000*N*(N-1)//2
D4=tuple(np.array([u,[sg*(-u[1]),sg*u[0]]],float)for u in [(1,0),(0,1),(-1,0),(0,-1)]for sg in (-1,1))
def ck(D,i):
    return D/f'chunk{i:02}.txt'
def generate(D,lo=0,hi=16):
    D.mkdir(parents=True,exist_ok=True)
    time_data={}
    times=D.parent/'native_cpu.json'
    if times.exists():time_data=json.loads(times.read_text()).get('chunks',{})
    with tempfile.TemporaryDirectory()as d:
        path=Path(d)/'shape_runner'
        subprocess.run(('c++','-std=c++17','-O3','-fopenmp',str(ROOT/'shape.cpp'),'-o',str(path)),check=True)
        a=subprocess.run([str(path),'--check'],capture_output=True,text=True,check=True)
        test=float(a.stdout);print('signed distance derivative check',test,flush=True)
        (D/'gradient_check.txt').write_text(repr(test)+'\n')
        for q in range(lo,hi,4):
            path0=ck(D,q)
            if path0.is_file():
                assert str(q)in time_data, ('complete canonical trace has missing CPU receipt',q)
                continue
            now=time.monotonic()
            R=subprocess.run([str(path),str(q),'4'],capture_output=True,text=True,check=True,timeout=30.)
            elapsed=time.monotonic()-now
            raw=[];timers=[];heads=[]
            for l in R.stdout.splitlines():
                p=l.split()
                if p[0]=='RUN':
                    heads.append((int(p[1]),int(p[2])))
                    timers.append((int(p[1]),ARMS[int(p[2])],float(p[3])))
                    raw.append(' '.join(p[:3]))
                else:raw.append(l)
            assert len(raw)==96 and heads==[(s,k)for s in range(q,q+4)for k in range(3)]
            time_data[str(q)]=dict(elapsed=elapsed,runs=timers)
            save(times,dict(chunks=time_data))
            path0.write_text('\n'.join(raw)+'\n')
            tot=math.fsum(t for r in time_data.values()for _,_,t in r['runs'])
            print('chunk',q,'finished; accumulated native thread CPU',round(tot,3),'sec',flush=True)
            if tot>CAP:raise TimeoutError('fixed main native CPU cap exceeded')
def load(C):
    R={}
    for q in range(0,16,4):
        for l in ck(C,q).read_text().splitlines():
            p=l.split()
            if p[0]=='RUN':
                s=int(p[1]);m=ARMS[int(p[2])];R[s,m]=[];a=R[s,m]
            else:
                assert p[0]=='STEP'
                a.append((int(p[1]),float(p[2]),float(p[3]),float(p[4]),np.asarray(p[5:],float).reshape(N,3)))
    assert len(R)==48 and all(len(r)==7 for r in R.values())
    for i in range(16):
        for m in ARMS[1:]:
            assert np.array_equal(R[i,'rounded'][0][-1],R[i,m][0][-1])
    return R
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
    return r,x
def trial(s,arm,P,D):
    r,A=legal(P,D,f'{arm}_seed{s:02}_hard')
    G=graph(A)
    return dict(seed=s,seed_integer=BASE+s,arm=arm,exact=r,hard_final_graph=G), A
def tighten(s,arm,A,D):
    P,L=centered(A);i,j,g,ds,choices=edges(P)
    R,Q,e=fit(P,L,choices,rad=.18,step=110)
    z=dict(seed=s,arm=arm,iterations=int(R.nit),status=int(R.status),true_separator_minimum=float(e),line_objective=float(R.fun))
    qq=None
    if e>=-1.6e-9:
        re,qq=legal(Q,D,f'{arm}_seed{s:02}_tight')
        z['exact']=re;z['hard_final_graph']=graph(qq)
    return z,qq
def identity(A,B):
    ua=np.asarray(bounds(A));ub=np.asarray(bounds(B))
    X=A[:,:2]-(ua[:2]+ua[2:])*.5;Y=B[:,:2]-(ub[:2]+ub[2:])*.5
    R=[]
    for i,U in enumerate(D4):
        d=np.linalg.norm((X@U.T)[:,None,:]-Y[None,:,:],axis=2)
        a=abs(wrap(np.linalg.det(U)*A[:,None,2]-B[None,:,2]))
        i0,j0=linear_sum_assignment(d*d+.25*a*a)
        ds=d[i0,j0];theta=np.degrees(a[i0,j0])
        x=float(np.sqrt(np.mean(ds*ds)));y=float(np.sqrt(np.mean(theta*theta)))
        k=dict(transform=i,center_rms=x,center_max=float(max(ds)),bearing_rms_degree=y,
               bearing_max_degree=float(max(theta)),assignment=j0.tolist())
        k['duplicate']=(x<=.045 and k['center_max']<=.14 and y<=4 and k['bearing_max_degree']<=10)
        R.append(k)
    return min(R,key=lambda x:(not x['duplicate'],x['center_rms']+.006*x['bearing_rms_degree']))
def dedup(seeds,packs):
    reps=[];classes=[]
    for s in sorted(seeds,key=lambda s:packs[s][0]):
        Q=packs[s][1]
        z=next((k for k,t in enumerate(reps)if identity(Q,packs[t][1])['duplicate']),None)
        if z is None:reps.append(s);classes.append([s])
        else:classes[z].append(s)
    return dict(representative_seeds=reps,clusters=classes)
def finalize(C,D):
    D.mkdir(parents=True,exist_ok=True)
    rec=load(C)
    cpu=json.loads((C.parent/'native_cpu.json').read_text())['chunks']
    assert len(cpu)==4
    tot=math.fsum(t for v in cpu.values()for _,_,t in v['runs'])
    assert tot<=CAP
    O={}
    for (s,m),st in rec.items():
        assert st[-1][:3]==(115000,0.,1.)
        assert np.all(np.isfinite(st[-1][-1]))
        r,A=trial(s,m,st[-1][-1],D);O[s,m]=(r,A)
        r['shape_free_start_sha']=hashlib.sha256(st[0][-1].tobytes()).hexdigest()
        r['shape_trace']= [dict(step=k,tau=t,gamma=g,hard_projection_only=graph(x))for k,t,g,L,x in st[1:-1]]
    exact_stats={};final={}
    for m in ARMS:
        H=[O[s,m]for s in range(16)]
        H.sort(key=lambda t:(t[0]['exact']['side'],t[0]['seed']))
        tight=[]
        for r,A in H[:3]:tight.append(tighten(r['seed'],m,A,D))
        best={r['seed']:(r['exact']['side'],A,r['exact']['csv'])for r,A in H}
        for v,A in tight:
            s=v['seed']
            if v.get('exact')and v['exact']['side']<best[s][0]:best[s]=(v['exact']['side'],A,v['exact']['csv'])
        eligible=[s for s,p in best.items()if p[0]<=GATE];near=[s for s,p in best.items()if p[0]<=NEAR]
        final[m]=best
        exact_stats[m]=dict(verified_raw=len(H),best_raw=H[0][0]['exact']['side'],
             raw_recovers_90=sum(r['exact']['side']<=GATE for r,A in H),raw_reaches_near=sum(r['exact']['side']<=NEAR for r,A in H),
             tight_attempts=[t for t,A in tight],final_minimum=min(p[0]for p in best.values()),median_final=statistics.median(p[0]for p in best.values()),
             recovered_90pct=len(eligible),reaches_near_known=len(near),best_seed=min(best,key=lambda j:(best[j][0],j)),
             sub_grid_seeds=sum(t[0]<5.999999 for t in best.values()),best_per_seed={s:t[0]for s,t in best.items()},
             seeds_reaching90=eligible,seeds_reaching_near=near,topologies_at_90=dedup(eligible,best),topologies_at_near=dedup(near,best),
             exact_pair_evals_per_seed=PAIR_BUDGET)
        print(m,exact_stats[m]['best_raw'],exact_stats[m]['final_minimum'],len(eligible),len(near),flush=True)
    for s in range(16):
        for m in ARMS:
            r,A=O[s,m];st=rec[s,m]
            r['late_hard_reference_contact_changes']=len(contact(st[-3][-1])^contact(A))
            r['nearest_center_changes_vs_matched']={n:len(neighbors(A)^neighbors(O[s,n][1]))for n in ARMS if n!=m}
    novelty=[]
    for s in exact_stats['rounded']['seeds_reaching_near']:
        a=O[s,'rounded'][0];V=final['rounded'][s][1];matches=[]
        for m in ARMS[1:]:
            for j in sorted(final[m]):
                I=identity(V,final[m][j][1]);I.update(arm=m,seed=j);matches.append(I)
        matched=next((x for x in matches if x['duplicate']),None)
        check0=(a['late_hard_reference_contact_changes']>=6 and min(a['nearest_center_changes_vs_matched'].values())>=6)
        novelty.append(dict(seed=s,raw_true_contact_transition=check0,
              duplicate_control=matched,best_alignment=min(matches,key=lambda k:k['center_rms']+.006*k['bearing_rms_degree']),
              passes_topology=bool(check0 and not matched)))
    gain=min(exact_stats['hard']['final_minimum'],exact_stats['equal_area_growth']['final_minimum'])-exact_stats['rounded']['final_minimum']
    paired={}
    for m in ARMS[1:]:
        A=exact_stats['rounded']['best_per_seed'];B=exact_stats[m]['best_per_seed']
        paired[m]=dict(rounded_wins=sum(A[s]<B[s]-1e-6 for s in A),ties=sum(abs(A[s]-B[s])<=1e-6 for s in A),
           rounded_loses=sum(A[s]>B[s]+1e-6 for s in A),median_control_minus_rounded=statistics.median(B[s]-A[s]for s in A))
    topo={m:dict(median_hard_contact_changes_late=statistics.median(O[s,m][0]['late_hard_reference_contact_changes']for s in range(16)),
              mean_tilted_over_12deg=statistics.mean(O[s,m][0]['hard_final_graph']['tilted_over_12deg']for s in range(16)),
              median_nearest_difference_vs_others={b:statistics.median(O[s,m][0]['nearest_center_changes_vs_matched'][b]for s in range(16))for b in ARMS if b!=m})
          for m in ARMS}
    a=exact_stats['rounded']
    gates=dict(near_exact=a['final_minimum']<=NEAR,
               minimum_two_hits=a['recovered_90pct']>=2,
               comparative_recovery=all(a['recovered_90pct']>exact_stats[m]['recovered_90pct'] and a['reaches_near_known']>exact_stats[m]['reaches_near_known']for m in ARMS[1:]),
               best_hard_side_advantage=gain>=.002,
               distinct_pose_with_real_topology=any(n['passes_topology']for n in novelty))
    receipt=dict(spec_sha=sha(ROOT/'preregister.json'),analytic_reference=REF,recovery_threshold=GATE,near_known_threshold=NEAR,
           analytic_gradient_check=dict(directions=200,max_abs_error=float((C/'gradient_check.txt').read_text())),budget=dict(seeds=16,steps_each=115000,pair_evals_per_arm=PAIR_BUDGET*16),
           summary=exact_stats,paired=paired,topology=topo,qualifying_topology_seeds=novelty,checks=gates,
           advantage_over_best_control=gain,passes=all(gates.values()),
           arms=[r for r,A in O.values()],nominal_hard_only_scored=True,n26_pose_data_read=False,production=False)
    save(D/'receipt.json',receipt)
    print('decision',receipt['passes'],gain,gates,topo,flush=True)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("out",type=Path)
    a.add_argument('--part',type=int,choices=(0,4,8,12));a.add_argument('--finalize-only',action='store_true');z=a.parse_args()
    C=z.out/'native_chunks'
    if not z.finalize_only:
        if z.part is None:generate(C)
        else:generate(C,z.part,z.part+4)
    if z.part is None:finalize(C,z.out/'final')
if __name__=='__main__':main()
