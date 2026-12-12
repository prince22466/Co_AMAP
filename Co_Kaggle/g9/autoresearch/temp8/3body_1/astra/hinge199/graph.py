"""Board 625c936c: original, unmatched S6 n199; support extraction only."""
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from decimal import Decimal as DD
import csv, io, json, hashlib, sys, time, warnings
from transfer_patch import verify
from refit import separating_axes
from cavity import half

THRESH=14.61458985
N=199

def sha(b):return hashlib.sha256(b).hexdigest()

def source(src):
    bb=src.read_bytes()
    rows=list(csv.DictReader(io.StringIO(bb.decode())))
    assert len(rows)==N and {int(r['n']) for r in rows}=={N}
    rows.sort(key=lambda r:int(r['square_id']))
    assert [int(r['square_id']) for r in rows]==list(range(N))
    p=np.asarray([[float(r[j]) for j in ('x','y','angle')] for r in rows])
    return p,bb

def support(p,W):
    # Maximize the virtual work of balancing compressive reactions. No primal
    # positions, tilts, or displacements are fitted.
    n=len(p);m=2*n
    i,j=np.triu_indices(n,1)
    u,h=separating_axes(p,i,j);k=len(i)
    ix=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),np.tile(np.arange(m),2),np.full(m,m)]
    jx=np.r_[np.arange(k).repeat(4),k+np.arange(2*m),k+m+np.arange(m)]
    val=np.r_[np.c_[u,-u].ravel(),np.repeat([1.,-1.,1.],m)]
    A=coo_matrix((val,(ix,jx)),shape=(m+1,k+2*m)).tocsc()
    load=np.r_[np.zeros(m),1.]
    cost=np.r_[h,np.tile(np.repeat(half(p[:,2]),2),2)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res=linprog(-cost,A_eq=A,b_eq=load,bounds=(0,None),method='highs-ds',
            options={'threads':1,'time_limit':10.,'presolve':True,
               'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    assert res.success,res.message
    active=np.flatnonzero(res.x>1e-7)
    edges=[dict(i=int(i[r]),j=int(j[r]),direction=u[r].tolist(),pressure=res.x[r],
             gap=float((p[i[r],:2]-p[j[r],:2])@u[r]-h[r])) for r in active if r<k]
    walls=[dict(i=int((r-k)%m//2),axis=int((r-k)%2),upper=bool(r>=k+m),pressure=res.x[r])
           for r in active if r>=k]
    return dict(bound=float(-res.fun),residual=float(abs(A@res.x-load).max()),
        edges=edges,walls=walls,variables=k+2*m,pressure_cutoff=1e-7)

def connected(adj,i,forbid):
    found={i}
    pending=[i]
    while pending:
        t=pending.pop()
        for v in adj[t]:
            if v not in found and (t,v)!=forbid and (v,t)!=forbid:
                found.add(v);pending.append(v)
    return found

def axes(theta):
    c=np.cos(theta);s=np.sin(theta)
    return np.array([[c,s],[-s,c]])

def identify(p,edge,adj):
    i,j=edge['i'],edge['j'];u=np.array(edge['direction'])
    a=connected(adj,i,(i,j))
    if j in a:return 'cycle',None
    b=connected(adj,j,(i,j))
    if abs(edge['gap'])>1e-7:return 'gap',None
    # A true corner has both material components away from the face cusp.
    if abs(np.sin(2*(p[i,2]-p[j,2])))<=1e-6:return 'parallel',None
    if np.max(abs(axes(p[i,2])@u))>=np.max(abs(axes(p[j,2])@u)):
        f,c,v=i,j,-u
    else:f,c,v=j,i,u
    F=axes(p[f,2]);C=axes(p[c,2])
    ix=int(np.argmax(abs(F@v)))
    assert abs(abs(F[ix]@v)-1)<1e-9
    signs=-np.sign(C@v)
    if np.min(abs(C@v))<1e-7:return 'not a corner',None
    pivot=p[c,:2]+.5*signs@C
    rel=pivot-p[f,:2]
    off=float(rel@F[1-ix])
    gap=float(rel@v-.5)
    assert abs(gap-edge['gap'])<1e-10
    if abs(off)>.5-1e-5:return 'not interior',None
    moving=sorted(min([a,b],key=lambda t:(len(t),min(t))))
    return 'qualified',dict(pair=[i,j],pressure=edge['pressure'],face=f,corner=c,face_axis=ix,
            face_sign=int(np.sign(F[ix]@v)),corner_signs=signs.astype(int).tolist(),
            pivot=pivot.tolist(),offset=off,gap=gap,moving=moving,component_sizes=[len(a),len(b)])

def main(src,o):
    p,bb=source(src)
    v=verify(bb,N)
    assert all(t['reason']=='ok' for t in v.values()),v
    W=max(DD(t['side']) for t in v.values())
    print('original S6 three paths',[(k,t['side']) for k,t in v.items()])
    assert abs(float(W)-14.61469119230214)<1e-9
    g=support(p,float(W));adj={}
    for e in g['edges']:
        a=e['i'];b=e['j']
        adj.setdefault(a,set()).add(b);adj.setdefault(b,set()).add(a)
    for w in g['walls']:adj.setdefault(w['i'],set())
    count={};ordered=[]
    for e in sorted(g['edges'],key=lambda t:(-t['pressure'],t['i'],t['j'])):
        reason,r=identify(p,e,adj)
        count[reason]=count.get(reason,0)+1
        if r is not None and len(ordered)<4:ordered.append(r)
    rec=dict(board='625c936c',source_sha=sha(bb),source_v20=v,threshold=THRESH,dual=g,
             core=sorted(adj),classification=count,preordered=ordered,cpu=time.process_time())
    (o/'graph.json').write_text(json.dumps(rec,indent=2)+'\n')
    print('dual bound',g['bound'],'residual',g['residual'],'tiles',len(adj),
          'pairs',len(g['edges']),'walls',len(g['walls']),count)
    for r in ordered:print(r['pair'],r['component_sizes'],r['offset'],r['gap'],r['pressure'])
    print('cpu',rec['cpu'])
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
