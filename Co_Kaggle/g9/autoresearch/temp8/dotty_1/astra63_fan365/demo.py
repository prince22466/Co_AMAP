"""Build the paid three-hole control; no solver result is a bound."""
from fan import *
from autoresearch.common.score_official import verify
import io,itertools
import pandas as pd
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
# Diagnostic only: one cut across three neighboring lanes of n365.
# All 92 selected support roles survive, including both terminal triples.
cut={33,35,36}
GATE=pt('19.594535464849556')
def audit(q):
    f=io.StringIO();w=csv.writer(f);w.writerow(['x','y','angle']);w.writerows(q);text=f.getvalue()
    r={'decimal':q,'python_float_repr':[tuple(repr(float(a))for a in x)for x in q]}
    for key,prec in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        tab=pd.read_csv(io.StringIO(text),float_precision=prec).to_csv(index=False)
        r[key]=[tuple(a[h]for h in ('x','y','angle'))for a in csv.DictReader(io.StringIO(tab))]
    cert={}
    for key,rows in r.items():
        n,score,loc,why=verify((len(q),rows))
        assert n==len(q)
        cert[key]=dict(side=loc,why=why)
    return cert

def control():
    refs=np.asarray(raw,float)
    t=(refs[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    def spread(t):return .5*(abs(np.cos(t))+abs(np.sin(t)))
    q=refs[:,:2].copy()
    q-=(q-spread(t)[:,None]).min(axis=0)
    # Force the two grains to turn, leave the central angles independent.
    angle=.7225
    t[1]=-angle;t[3:29]=-angle;t[42:69]=angle
    t[list(upright)]=0
    axes=np.stack((np.column_stack((np.cos(t),np.sin(t))),
                   np.column_stack((-np.sin(t),np.cos(t)))),axis=1)
    pairs=sorted(cKDTree(q).query_pairs(1.82))
    n=len(t);m=2*n+1
    a=lil_matrix((len(pairs)+4*n,m));b=np.zeros(a.shape[0]);z=0
    for i,j in pairs:
        if i in cut or j in cut:continue
        # Construct only; no topology assumption in the proof.
        ax=np.concatenate((axes[i],axes[j]))
        proj=ax@(q[j]-q[i]);k=np.argmax(abs(proj))
        v=ax[k]*np.sign(proj[k])
        a[z,2*i:2*i+2]=v;a[z,2*j:2*j+2]=-v
        b[z]=-(.5+spread(t[i]-t[j]))
        z+=1
    for i in range(n):
        if i in cut:continue
        for j in [0,1]:
            a[z,2*i+j]=1;a[z,-1]=-1;b[z]=-spread(t[i]);z+=1
            a[z,2*i+j]=-1;b[z]=-spread(t[i]);z+=1
    c=np.zeros(m);c[-1]=1
    bounds=[(x-d,x+d)for i,xy in enumerate(q)for x in xy
            for d in [(.038 if i in sentinels else .045 if i in inside else .14)]]+[(0,None)]
    v=linprog(c,A_ub=a[:z].tocsr(),b_ub=b[:z],bounds=bounds,
        options=dict(threads=1,primal_feasibility_tolerance=1.e-9,dual_feasibility_tolerance=1.e-9))
    assert v.success
    q=(v.x[:-1].reshape(-1,2)-v.fun/2)*(1+3.e-8)
    return {i:tuple(repr(float(z))for z in [*q[i],t[i]])for i in range(n)if i not in cut}

def check(q):
    box=pt('19.59406')
    assert set(q)==set(range(365))-cut and sentinels.issubset(q)
    centers={i:(rat(x),rat(y))for i,(x,y,t)in q.items()}
    angles={i:rat(t)for i,(x,y,t)in q.items()}
    for i in sentinels:
        a=pt(0) if i in upright else pt('.7225')*(1 if i>=42 else -1)
        assert not abs(a-angles[i]).h
    low=min((box/2-abs(x)-H(angles[i])).l for i,xy in centers.items()for x in xy)
    assert low>0 and sm(box,GATE)
    m=K;pairs=0
    ax={i:[vec(a,b)for b in (0,1)]for i,a in angles.items()}
    for i,j in itertools.combinations(q,2):
        pairs+=1
        g=diff(centers[j],centers[i]);k=pt('.5')+H(angles[i]-angles[j])
        d=max((abs(dot(a,g))-k).l for a in ax[i]+ax[j])
        m=min(m,d)
    assert m>0 and pairs==65341
    drift=[sum((abs(x+box/2-y).h)**2 for x,y in zip(centers[i],P[i]))for i in sentinels]
    assert max(drift)<R.l**2
    # True corridor count, not just a list of intended bridge labels.
    uv1={i:((x+y)/Rt,(y-x)/Rt)for i,(x,y)in centers.items()}
    inner=[i for i,(u,v)in uv1.items()if big(u,uv1[28][0])and sm(u,uv1[44][0])
        and big(v,'.61')and sm(v,'.87')]
    assert inner==[32,38,41]
    return dict(pairs=pairs,min_pair_K=m,min_wall_K=low,side_box_K=box.h,
          max_support_drift_squared_K2=max(drift),bridge=inner)

def run(out,write):
    q=control();assert len(q)==362
    cert=audit(list(q.values()))
    assert all(v['side'] and float(v['side'])<19.59406 for v in cert.values())
    original=audit(raw)
    assert original['decimal']['side']and abs(float(original['decimal']['side'])-19.599535464849556)<1.e-10
    receipt=dict(source=source,K=K,n365=original,paid_362=cert,guards=check(q))
    f=io.StringIO();w=csv.writer(f,lineterminator='\n');w.writerow(['source_label','x','y','angle'])
    w.writerows((i,*z)for i,z in q.items())
    for name,obj in [('audit.json',json.dumps(receipt,sort_keys=True,indent=2)+'\n'),('paid_362.csv',f.getvalue())]:
        if write:(out/name).write_text(obj)
        else:assert (out/name).read_text()==obj
    print(receipt)
if __name__=='__main__':run(Path(sys.argv[1]),'--write'in sys.argv)

