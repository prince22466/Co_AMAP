"""One bounded set of frozen-angle starts. No action when imported."""
from model import *
import time,resource
from scipy.optimize import linprog
clk=time.process_time

def hardlp(base,p):
    i,j=base.i,base.j
    u,h,_,selected,_,_=axes(p,i,j)
    m=len(i)
    row=np.r_[np.repeat(np.arange(m),4),np.repeat(np.arange(m,m+4*N),2)]
    col=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),np.c_[np.repeat(np.arange(2*N),2),np.full(4*N,2*N)].ravel()]
    val=np.r_[np.column_stack([u,-u]).ravel(),np.tile([-1.,-.5,1.,-.5],2*N)]
    A=coo_matrix((val,(row,col)),shape=(m+4*N,2*N+1)).tocsc()
    b=np.r_[-h,-np.repeat(half(p[:,2]),4)]
    bounds=[(z-C,z+C)for z in base.p[:,:2].ravel()]+[(0.,None)]
    start=clk()
    r=linprog(np.r_[np.zeros(2*N),1.],A_ub=A,b_ub=b,bounds=bounds,method='highs-ipm',options=dict(
        presolve=True,time_limit=2.,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    receipt=dict(status=int(r.status),message=r.message,cpu=clk()-start,optimal=bool(r.success),iterations=int(r.nit) if r.nit is not None else None)
    if not r.success:return receipt,None,{}
    q=np.c_[r.x[:-1].reshape(-1,2),p[:,2]]
    mult=-r.ineqlin.marginals
    dual=mult[:m]; ml=(dual>1e-7)
    support=old_projection(q,i,j,u)
    residual=(A@r.x-b).max()
    receipt.update(width=r.x[-1],residual=residual,clearance=min(support),max_shift=abs(q[:,:2]-base.p[:,:2]).max(),
         trust_limit_count=int((abs(q[:,:2]-base.p[:,:2])>=C-1e-8).sum()),
         loaded_pairs=int(ml.sum()),loaded_in_strip=int((ml&base.incident).sum()),
         loaded_through=(ml[:,None]&base.eligible).sum(0),dual_wall_sums=mult[m:].reshape(N,4).sum(0),
         loaded_trust=int((abs(r.upper.marginals[:-1])+abs(r.lower.marginals[:-1])>1e-7).sum()),
         changed_choices=int((selected!=base.owner).sum()))
    assert residual<=1.01e-9 and receipt['max_shift']<=C+1.01e-9
    return receipt,q,dict(p=q,selected=selected,dual=mult,up=r.upper.marginals,lo=r.lower.marginals)
def run(file,out):
    base=Source(file)
    meta=base.metadata()
    save(out/'source.json',meta)
    t=dict(arms={},num_lp=0)
    def log():
        t['cpu']=clk()
        save(out/'trial.json',t)
    guard=base.encode(base.p)
    (out/'guard.csv').write_bytes(guard)
    t['guard']=inspect(guard,base,'guard',float(L))
    print('guard',t['guard']['valid'],t['guard']['side'],clk())
    if not t['guard']['valid']:
        t['stop']='guard failure';log();return
    log()
    for name in ['zero']+[k+'_'+v+'_'+s for v in ['small','large']for s in ['plus','minus']for k in ['gradient','constant']]:
        a=t['arms'][name]=dict(steps=[])
        p=base.planned(name)
        for stage in range(2):
            assert t['num_lp']<18
            if clk()>84:
                t['stop']='insufficient time';log();return
            t['num_lp']+=1
            r,p,ev=hardlp(base,p)
            a['steps'].append(r)
            if ev:np.savez_compressed(out/(name+'_'+str(stage)+'.npz'),**ev)
            print(name,stage,r['status'],r.get('width'),r.get('loaded_through'),clk())
            log()
            if p is None:break
        if p is None:continue
        raw=base.encode(p)
        (out/(name+'.csv')).write_bytes(raw)
        a['end']=inspect(raw,base,name,r['width'])
        print('end',name,a['end']['valid'],a['end']['side'],clk())
        log()
    t['stop']='completed'
    log()
if __name__=='__main__': run(sys.argv[1],Path(sys.argv[2]))
