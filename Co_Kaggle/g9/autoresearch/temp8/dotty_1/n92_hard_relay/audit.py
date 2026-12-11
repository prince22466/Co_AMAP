"""Independent explicit SAT audit of proposed simultaneous reentries."""
import argparse, csv, hashlib, json, math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.n92_collective.collective import center
from autoresearch.temp8.dotty_1.n92_hard_relay.relay import MOVERS,CARRIERS,phase_plan,SRC,WIDTHS,CORE,cut_metric
from autoresearch.temp8.dotty_1.n92_lobes.topology_audit import peak,reserve
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes
C=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
def poly(t):
    x,y,a=t
    c,s=math.cos(a),math.sin(a)
    return C@[[c,s],[-s,c]]+[x,y]
def sep(U,V):
    A=np.r_[U[1]-U[0],U[3]-U[0],V[1]-V[0],V[3]-V[0]].reshape((4,2))
    F=U@A.T;G=V@A.T
    return float(np.max(np.maximum(G.min(0)-F.max(0),F.min(0)-G.max(0))))
def walls(P):
    return WIDTHS[-1]/2-float(abs(P).max())
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('source_root',type=Path);a.add_argument('run',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    [(n,raw)]=list(groups(z.source_root/SRC));assert n==91
    P=center(np.asarray(raw,float));R=json.loads((z.run/'receipt.json').read_text())
    scope=[]
    for j in range(3):
        targets=phase_plan(P,j);Q=P.copy();Q[list(MOVERS)]=targets
        A=[poly(p)for p in Q]
        risks=[]
        for i in MOVERS:
            hits=sorted((sep(A[i],A[k]),k)for k in range(n)if k not in (*MOVERS,*CARRIERS))
            movhits=sorted((sep(A[i],A[k]),k)for k in MOVERS if k!=i)
            released=sorted((sep(A[i],A[k]),k)for k in CARRIERS)
            risks.append(dict(label=i,left_wall_and_other_margin=walls(A[i]),
                 still_held_conflicts_above_002=[dict(label=k,depth=-v) for v,k in hits if v<-.002],
                 other_intended_landing_conflicts=[dict(label=k,depth=-v)for v,k in movhits if v<-1e-8],
                 released_support_hits=[dict(label=k,depth=-v)for v,k in released if v<-.002]))
        scope.append(dict(plan=j,risks=risks,original_core_widths_at_pure_endpoint=cut_metric(Q)))
    sample=[]
    for U in R['runs']:
        for r in U['saved']:
            p=z.run/r['witness']['csv'];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['witness']['sha256']
            [(q,rows)]=list(groups(p));assert q==n;P0=np.asarray(rows,float)
            w=routes(n,rows);assert all(x['side']for x in w.values())
            S=dict(file=p.name,sha256=r['witness']['sha256'],side=max(float(x['side'])for x in w.values()),full_polygon_peak=[peak(P0,a)for a in (0,1)],
                   core_projection_reserve=[reserve(P0,a)for a in (0,1)],cores_from_original=cut_metric(P0))
            sample.append(S)
    (D/'receipt.json').write_text(json.dumps(dict(preliminary_scope='direct simultaneous waypoint placement and held obstacles; not an impossibility over mobile labels',
                  source_wall_70_x=float(P[70,0]),outward_impossible_by=float(-(P[70,0]-.891584-.5)-WIDTHS[-1]/2),
                  plans=scope,audited_archived_files=sample),indent=2)+'\n')
    print([(a['plan'],[(r['label'],[(b['label'],round(b['depth'],4))for b in r['still_held_conflicts_above_002'][:5]])for r in a['risks']])for a in scope])
if __name__=='__main__':main()
