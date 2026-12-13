"""Integer support-separator certificates for the two triplet n146 rotation preflight."""
import json,sys
from itertools import product,combinations
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from autoresearch.temp8.dotty_1.astra63_wing146.seats import place,W,t,AX,loadspec,save
S=10**9
RNUM,RDEN=1,4
RELAX=200000
ROOT=Path(__file__).resolve().parent
TRIPS=json.loads((ROOT/'scope.json').read_text())['changed_triplets']
CORE=[[31,32,42,43,46,56,65,57,122],[88,100,101,112,114,127,87,74]]
def instance(ids,update):
    q=place(W);a=t.copy();a[update]=np.deg2rad(38.5)
    normals=np.rint(np.c_[np.cos(a),np.sin(a)]*S).astype('int64').tolist()
    assert all(abs(c*c+s*s-S*S)<3*S for c,s in normals)
    return dict(ids=list(map(int,ids)),seat_ids=AX.tolist(),normals=normals,
           places=np.rint(q[:,:2]*S).astype('int64').tolist(),scale=S,radius=[RNUM,RDEN],allowance=RELAX)
def system(inst):
    ids=inst['ids'];ax=inst['seat_ids'];Ns=inst['normals']
    q=inst['places'];dct={x:i for i,x in enumerate(ids)}
    rows=[];must=[];clauses=[]
    for x,y in list(combinations(ids,2))+list(product(ids,ax)):
        # Include all distinct signed normals on either square.
        allow=[]
        c,s=Ns[x];d,e=Ns[y]
        span=(S*S+abs(c*d+s*e)+abs(c*e-s*d))//(2*S)
        dirs=[(c,s),(-s,c)]
        if (d,e)!=(c,s):dirs.extend([(d,e),(-e,d)])
        for k,n in enumerate(dirs):
            for sign in (-1,1):
                u=[j*sign for j in n]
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
    D=Path(sys.argv[1]);D.mkdir(exist_ok=True,parents=True)
    windows=loadspec()['window_labels']
    jobs=[('top_reconnect',CORE[0],[]),('bottom_reconnect',CORE[1],TRIPS[1]),('bottom_control',CORE[1],[])]
    for k in range(2):
        for m in range(7):
            update=[v for j,v in enumerate(TRIPS[k]) if m&(1<<j)]
            jobs.append((f'minimal_{k}_{m}',windows[k],update))
    rows=[]
    for name,ids,update in jobs:
        ins=instance(ids,update)
        path=D/f'{name}.json'
        if '--verify' not in sys.argv:
            tree=build(ins)
            path.write_text(json.dumps(dict(instance=ins,tree=tree),separators=(',',':'))+'\n')
        item=json.loads(path.read_text())
        assert item['instance']==ins
        row=verify(ins,item['tree'])
        row.update(name=name,update=update)
        print(name,row['leaves'],row['min_separation_deficit'],flush=True)
        rows.append(row)
    if '--verify' not in sys.argv:save(D/'summary.json',rows)
if __name__=='__main__':main()

