"""Finite SAT disjunction proof of a necessary 2-label deficit near two 8-tile wing windows."""
import json,sys
from itertools import product,combinations
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from .seats import basis,loadspec,save
S=10**9
RNUM,RDEN=7,20
RELAX=400000
def instance(p,L,t,ax,ids):
    # All integer constants for the normalized model.
    c=int(round(S*np.cos(t[16])));s=int(round(S*np.sin(t[16])))
    assert abs(c*c+s*s-S*S)<3*S
    assert max(abs(t[ids]-t[16]))<1e-12
    return dict(ids=list(map(int,ids)),seat_ids=list(map(int,ax)),normal=[c,s],
           places=np.rint(p[:,:2]*S).astype('int64').tolist(),scale=S,radius=[RNUM,RDEN],allowance=RELAX)
def system(inst):
    ids=inst['ids'];ax=inst['seat_ids'];c,s=inst['normal']
    q=inst['places'];dct={x:i for i,x in enumerate(ids)}
    dirs=[(c,s),(-s,c),(S,0),(0,S)]
    rows=[];must=[];clauses=[]
    for x,y in list(combinations(ids,2))+list(product(ids,ax)):
        # Unit axes include the other square's directions where different.
        allow=[]
        for k in range(2 if y in dct else 4):
            for sign in (-1,1):
                u=[j*sign for j in dirs[k]]
                # Integer-scaled separation needs (1+c+s)/2 against a frame
                # seat or 1 against another retained wing tile. Round down.
                span=S if y in dct else (S+c+s)//2
                b=span-RELAX+sum((q[x][a]-q[y][a])*u[a] for a in range(2))//S
                A=[0]*(2*len(ids))
                for a in range(2):
                    A[2*dct[x]+a]=-u[a]
                    if y in dct:A[2*dct[y]+a]=u[a]
                sup=RNUM*sum(abs(v)for v in A)
                if sup>=RDEN*b:
                    allow.append(len(rows))
                    rows.append((A,b,(x,y,k,sign)))
        assert allow
        if any(-RNUM*sum(abs(v)for v in rows[i][0])>=RDEN*rows[i][1] for i in allow):continue
        if len(allow)==1:must.extend(allow)
        else:clauses.append(allow)
    return rows,must,clauses

def gap(rows,used,weights):
    # Exact integer check: nonnegative combination of lower bounds exceeds
    # the maximum possible value of its left hand side in the trust box.
    assert weights and all(type(z)==int and z>0 and i in used for i,z in weights)
    v=[0]*len(rows[0][0]);k=0
    for i,z in weights:
        A,b,_=rows[i]
        k+=z*b
        for j,a in enumerate(A):v[j]+=a*z
    g=RDEN*k-RNUM*sum(abs(a) for a in v)
    assert g>0,g
    return g/(RDEN*S*sum(z for i,z in weights))

def build(inst):
    A,F,B=system(inst)
    P=np.asarray([a for a,b,n in A],float)/S
    y=np.asarray([b for a,b,n in A],float)/S
    d=P.shape[1];r=RNUM/RDEN
    def rec(used,avail):
        M=linprog(np.r_[np.zeros(d),1.],A_ub=-np.c_[P[used],np.ones(len(used))],
            b_ub=-y[used],bounds=[(-r,r)]*d+[(None,None)],method='highs',
            options={'presolve':False,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert M.success
        if M.fun>1e-8:
            w=[[i,round(-float(z)*S)] for i,z in zip(used,M.ineqlin.marginals) if round(-float(z)*S)>0]
            gap(A,used,w)
            return [0,w]
        D=P@M.x[:-1]-y
        val,j=min((max(D[B[j]]),j)for j in avail)
        assert val<-1e-8,('unclosed branch',val)
        return [1,j,[rec(used+[i],avail-{j})for i in B[j]]]
    return rec(F,set(range(len(B))))

def verify(inst,tree):
    rows,U,C=system(inst)
    def visit(node,used,avail):
        if node[0]==0:return [gap(rows,used,node[1])]
        _,j,nxt=node
        assert j in avail and len(nxt)==len(C[j])
        return sum([visit(child,used|{k},avail-{j})for k,child in zip(C[j],nxt)],[])
    vals=visit(tree,set(U),set(range(len(C))))
    return dict(ids=inst['ids'],leaves=len(vals),min_separation_deficit=min(vals),
                mandatory=len(U),ambiguous=len(C),all_checks='strict integer')

def main():
    D=Path(sys.argv[1]);D.mkdir(parents=True,exist_ok=True)
    spec=loadspec()
    q,L,t,ax,_=basis(D=None)
    records=[]
    for m,ids in enumerate(spec['window_labels']):
        inst=instance(q,L,t,ax,ids); f=D/f'barrier_{m}.json'
        if '--verify' not in sys.argv:save(f,dict(instance=inst,tree=build(inst)))
        rec=json.loads(f.read_text());assert rec['instance']==inst
        out=verify(inst,rec['tree']);records.append(out);print(out,flush=True)
    if '--verify' not in sys.argv:save(D/'barrier_audit.json',records)
if __name__=='__main__':main()

