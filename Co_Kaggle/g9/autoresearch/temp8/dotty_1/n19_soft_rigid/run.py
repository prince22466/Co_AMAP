"""Blind n19 shape continuation: exact hard endpoints only."""
import argparse, hashlib, json, math, statistics, subprocess, tempfile, time
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import bounds
from autoresearch.common.score_official import load_sides
from autoresearch.temp8.dotty_1.interior_excision.cut import SIDES
from autoresearch.temp8.dotty_1.n115_material_transport.transport import exact,wrap
from autoresearch.temp8.dotty_1.vacancy_relax import repair_uniform
from autoresearch.temp8.dotty_1.contact_branches.branches import centered,edges,fit
from autoresearch.temp8.dotty_1.n86_cavity.cavity import save,sha
ROOT=Path(__file__).parent
N=19
GATE=4.897056274847716
ARMS=('rounded','hard','equal_area_growth')
PAIR_BUDGET=11500*N*(N-1)//2
SOURCE=3202501
def run_cpp():
    with tempfile.TemporaryDirectory()as d:
        path=Path(d)/'shape_runner'
        subprocess.run(('c++','-std=c++17','-O3','-fopenmp',str(ROOT/'shape.cpp'),'-o',str(path)),check=True)
        a=subprocess.run([str(path),'--check'],capture_output=True,text=True,check=True)
        test=float(a.stdout)
        print('native analytic directional check',test,flush=True)
        w=time.monotonic()
        q=subprocess.run([str(path)],capture_output=True,text=True,check=True)
        print('native complete',time.monotonic()-w,flush=True)
    records={};timer={a:[]for a in ARMS}
    for l in q.stdout.splitlines():
        p=l.split()
        if p[0]=='RUN':
            s=int(p[1]);a=ARMS[int(p[2])];timer[a].append(float(p[3]))
            R=[];records[s,a]=R
        else:
            assert p[0]=='STEP'
            R.append((int(p[1]),float(p[2]),float(p[3]),float(p[4]),np.asarray(p[5:],float).reshape(N,3)))
    assert len(records)==96 and all(len(x)==7 for x in records.values())
    for i in range(32):
        assert np.array_equal(records[i,ARMS[0]][0][-1],records[i,ARMS[1]][0][-1])
        assert np.array_equal(records[i,ARMS[0]][0][-1],records[i,ARMS[2]][0][-1])
    return records,timer,test
def contact(P):
    I,J,V,_,_=edges(P)
    D=np.linalg.norm(P[I,:2]-P[J,:2],axis=1)
    g=V.max(1)
    return {(int(i),int(j))for i,j,h,z in zip(I,J,g,D)if h<=.055 and z<1.46}
def neighbors(P):
    X=P[:,:2]
    a=np.linalg.norm(X[:,None,:]-X[None,:,:],axis=2)
    return {tuple(sorted((i,int(j))))for i in range(N)for j in np.argsort(a[i],kind='stable')[1:3]}
def graph(P):
    H=contact(P);D=np.bincount([v for e in H for v in e],minlength=N)
    i,j,g,_,_=edges(P)
    a=abs(wrap(P[:,2]))
    peak=max(0.,-float(g.max(1).min()))
    return dict(hard_reference_contact_edges=sorted(H),nearest_contact_edges=sorted(neighbors(P)),
          degree_histogram=np.bincount(D).tolist(),tilted_over_12deg=int(np.sum(a>math.radians(12))),
          tilted_over_25deg=int(np.sum(a>math.radians(25))),peak_true_hard_overlap=peak)
def legal(P,D,name):
    x,w=repair_uniform(P)
    assert w is not None
    r=exact(x,float(w),D,name)
    assert r['side']
    # Preserve the same hard nominal units; only center distances expand.
    return r,x
def stage(s,arm,P,D):
    r,A=legal(P,D,f'{arm}_seed{s:02}_hard')
    G=graph(A)
    return dict(seed=s,seed_integer=SOURCE+s,arm=arm,exact=r,hard_final_graph=G), A
def tighten(s,arm,A,D):
    P,L=centered(A);i,j,g,ds,choices=edges(P)
    R,Q,e=fit(P,L,choices,rad=.18,step=110)
    z=dict(seed=s,arm=arm,iterations=int(R.nit),status=int(R.status),true_separator_minimum=float(e),line_objective=float(R.fun))
    if e>=-1.6e-9:
        re,qq=legal(Q,D,f'{arm}_seed{s:02}_tight')
        z['exact']=re;z['hard_final_graph']=graph(qq)
    return z
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("scalar_csv",type=Path);a.add_argument("out",type=Path);a.add_argument('--timing',type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    assert sha(z.scalar_csv)==SIDES
    REF=float(load_sides(z.scalar_csv)[N])
    assert abs(REF-(3+4*math.sqrt(2)/3))<3e-8 and abs((5+.9*(REF-5))-GATE)<3e-9
    rec,CPU,err=run_cpp()
    O={};G={}
    for (s,m),st in rec.items():
        assert st[-1][:3]==(11500,0.,1.)
        assert np.all(np.isfinite(st[-1][-1]))
        r,A=stage(s,m,st[-1][-1],D);O[s,m]=(r,A)
        r['shape_free_start_sha']=hashlib.sha256(st[0][-1].tobytes()).hexdigest()
        r['shape_trace']= [dict(step=k,tau=t,gamma=g,hard_projection_only=graph(x))for k,t,g,L,x in st[1:-1]]
        # Do not score intermediary soft or resizing states.
    exact_stats={}
    for m in ARMS:
        H=[O[s,m]for s in range(32)]
        H.sort(key=lambda t:(t[0]['exact']['side'],t[0]['seed']))
        tight=[]
        for r,A in H[:3]:tight.append(tighten(r['seed'],m,A,D))
        best={r['seed']:r['exact']['side']for r,A in H}
        for v in tight:
            if v.get('exact'):best[v['seed']]=min(best[v['seed']],v['exact']['side'])
        exact_stats[m]=dict(verified_raw=len(H),best_raw=H[0][0]['exact']['side'],
             tight_attempts=tight,final_minimum=min(best.values()),median_final=statistics.median(best.values()),
             recovered_90pct=sum(t<=GATE for t in best.values()),best_seed=min(best,key=lambda j:(best[j],j)),
             sub_grid_seeds=sum(t<4.999999 for t in best.values()),best_per_seed=best,
             exact_pair_evals_per_seed=PAIR_BUDGET)
        print(m,exact_stats[m]['best_raw'],exact_stats[m]['final_minimum'],exact_stats[m]['recovered_90pct'],flush=True)
    for s in range(32):
        for m in ARMS:
            r,A=O[s,m];st=rec[s,m]
            r['late_hard_reference_contact_changes']=len(contact(st[-3][-1])^contact(A))
            r['nearest_center_changes_vs_matched']={n:len(neighbors(A)^neighbors(O[s,n][1]))for n in ARMS if n!=m}
    # Width alone cannot pass. Compare raw hard restoration geometry even if equal downstream polish tightens it.
    pass_through=[]
    for s in range(32):
        a=O[s,'rounded'][0]
        if (exact_stats['rounded']['best_per_seed'][s]<=GATE and a['late_hard_reference_contact_changes']>=6
            and min(a['nearest_center_changes_vs_matched'].values())>=4):pass_through.append(s)
    gain=min(exact_stats['hard']['final_minimum'],exact_stats['equal_area_growth']['final_minimum'])-exact_stats['rounded']['final_minimum']
    paired={}
    for m in ARMS[1:]:
        A=exact_stats['rounded']['best_per_seed'];B=exact_stats[m]['best_per_seed']
        paired[m]=dict(rounded_wins=sum(A[s]<B[s]-1e-6 for s in A),ties=sum(abs(A[s]-B[s])<=1e-6 for s in A),
           rounded_loses=sum(A[s]>B[s]+1e-6 for s in A),median_control_minus_rounded=statistics.median(B[s]-A[s]for s in A))
    topo={m:dict(median_hard_contact_changes_late=statistics.median(O[s,m][0]['late_hard_reference_contact_changes']for s in range(32)),
              mean_tilted_over_12deg=statistics.mean(O[s,m][0]['hard_final_graph']['tilted_over_12deg']for s in range(32)),
              median_nearest_difference_vs_others={b:statistics.median(O[s,m][0]['nearest_center_changes_vs_matched'][b]for s in range(32))for b in ARMS if b!=m})
          for m in ARMS}
    R=dict(spec_sha=sha(ROOT/'preregister.json'),scalar_table_sha=SIDES,held_reference_only=REF,recovery_threshold=GATE,
           analytic_gradient_check=dict(directions=200,max_abs_error=err),budget=dict(seeds=32,steps_each=11500,pair_evals_per_arm=PAIR_BUDGET*32),
           summary=exact_stats,paired=paired,topology=topo,qualifying_topology_seeds=pass_through,
           advantage_over_best_control=gain,passes=bool(pass_through and gain>=.002),
           arms=[r for r,A in O.values()],nominal_hard_only_scored=True,n19_pose_file_read=False,production=False)
    save(D/'receipt.json',R)
    if z.timing:
        save(z.timing,dict(note='thread CPU seconds measured independently; not canonical or expected byte-identical',
              native_CPU_seconds_each={m:[float(t)for t in V]for m,V in CPU.items()},
              totals={m:math.fsum(V)for m,V in CPU.items()},median={m:statistics.median(V)for m,V in CPU.items()}))
    print('decision',R['passes'],gain,pass_through,topo,flush=True)
if __name__=='__main__':main()
