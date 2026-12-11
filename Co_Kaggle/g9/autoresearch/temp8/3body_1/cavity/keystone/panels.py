"""Re-register two 5x5 panels of the larger donor; jointly choose the deletion."""
from pathlib import Path
import math, json, hashlib, sys, time
from decimal import Decimal
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from unload import Bank
from choose import align
from transfer import read, length
from transfer_patch import verify,group,serialize
from precision import polish

def turn(q,panel,degree):
    a=math.radians(degree);co=math.cos(a);si=math.sin(a);center=q[panel,:2].mean(0)
    q[panel,:2]=(q[panel,:2]-center)@np.array([[co,si],[-si,co]])+center
    q[panel,2]+=a
def fixture(out):
    xy=np.array([(x,y) for x in [-.5,.5] for y in [-.5,.5]])
    q=np.c_[xy,np.zeros(4)];turn(q,np.arange(4),45)
    q=np.r_[q,[[2.7,2.7,0.]]];q=align(q);q[:,:2]*=1+1e-6
    rows=[]
    for deg in [0,-45]:
        c=q.copy();turn(c,np.arange(4),deg)
        b=Bank(c,2);b.make(b.p);rr=[]
        for i in [None,0,1,2,3,4]:
            z=b.solve(i)
            if z is None:continue
            val,p=z;bb=serialize(p);ck=verify(bb,len(p))
            if all(t['reason']=='ok' for t in ck.values()):
                rr.append(dict(removed=i,side=str(max(Decimal(x['side']) for x in ck.values())),v20=ck))
                if i==4 and deg==-45:(out/'panel_control.csv').write_bytes(bb)
        rows.append(dict(degree=deg,arms=rr))
    assert min(Decimal(x['side']) for x in rows[0]['arms'] if x['removed'] is not None)>Decimal('2.1')
    assert all(Decimal(x['side'])>Decimal('2.1') for row in rows for x in row['arms'] if x['removed'] is None)
    assert min(Decimal(x['side']) for x in rows[1]['arms'] if x['removed'] is not None)<Decimal('2.01')
    return rows

def terminal(src,out):
    ctl=fixture(out);(out/'panel_control.json').write_text(json.dumps(ctl,indent=2))
    n=290; donor=291; source=verify(group(src,n),n);p=align(read(src,[donor])[donor])
    ids=np.flatnonzero(abs(np.sin(2*p[:,2]))>.3);tr=cKDTree(p[ids,:2])
    c,lab=connected_components(tr.sparse_distance_matrix(tr,1.08,output_type='coo_matrix'));assert c==2
    panels=[ids[lab==k] for k in range(c)];assert [len(x) for x in panels]==[25,25]
    # Predeclared coarse menu. Antisymmetric, symmetric and single-panel variants.
    configs=[(0,0)]
    for deg in [3,12,24]:
        configs.extend([(deg,deg),(deg,-deg),(-deg,deg),(-deg,-deg),(0,deg),(deg,0),(0,-deg),(-deg,0)])
    results=[];best={};t0=time.perf_counter()
    for a,b in configs:
        q=p.copy();turn(q,panels[0],a);turn(q,panels[1],b)
        model=Bank(q,.8);model.make(model.p);no=model.solve()
        trials=[];valid_candidates=[];raw=None;raw_by_id={}
        for i in range(donor):
            r=model.solve(i)
            if r is not None:
                val,z=r;trials.append(float(val))
                if raw is None or val<raw[0]:raw=val,z,i
                if val<float(source['decimal']['side'])+2e-6:
                    # For a tied plateau, record all eligible, then audit all
                    # genuinely lower raw outcomes and the strongest near tie.
                    raw_by_id[i]=(val,z)
            else:trials.append(None)
        if raw is not None:
            valid_candidates=[(raw[2],raw[1])]
            valid_candidates += [(i,z) for i,(val,z) in raw_by_id.items() if val<float(source['decimal']['side']) and i!=raw[2]]
        row=dict(degrees=[a,b],translation_radius=.8,valid_linear=len([x for x in trials if x is not None]),
                 intact_linear_side=None if no is None else float(no[0]),
                 near_incumbent=len(raw_by_id),best_linear=None if raw is None else raw[0],
                 best_removed=None if raw is None else raw[2],all_deletion_sides=trials,metric_replays=[])
        for i,z in valid_candidates:
            qualities=[]
            for h in [None,1e-10,1e-12]:
                zz=z if h is None else polish(z,h)[0]
                if zz is None:continue
                bb=serialize(zz);ck=verify(bb,n)
                if all(t['reason']=='ok' for t in ck.values()):qualities.append((max(Decimal(x['side']) for x in ck.values()),bb,ck))
            if not qualities:continue
            val,bb,ck=min(qualities,key=lambda x:x[0]);arm='delete_center_only' if a==b==0 else 'rotated'
            rec=dict(removed=i,bearings=[a,b],side=str(val),v20=ck,sha256=hashlib.sha256(bb).hexdigest(),
                     strict_gain=all(Decimal(ck[k]['side'])<Decimal(source['decimal']['side']) for k in ck))
            row['metric_replays'].append(rec)
            if arm not in best or val<best[arm][0]:best[arm]=val,bb,rec
        results.append(row)
        print((a,b),row['valid_linear'],row['best_linear'],row['best_removed'],round(time.perf_counter()-t0,1),flush=True)
    for k,(_,bb,r) in best.items():(out/f'n290_{k}.csv').write_bytes(bb)
    import gzip
    (out/'angles.json.gz').write_bytes(gzip.compress(json.dumps(results).encode(),mtime=0))
    summary=dict(n=n,donor=donor,source=source,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                 panels=[x.tolist() for x in panels],configurations=len(configs),solves=len(configs)*donor,
                 successful_lp=sum(x['valid_linear'] for x in results),best={k:v[2] for k,v in best.items()})
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':terminal(*map(Path,sys.argv[1:3]))
