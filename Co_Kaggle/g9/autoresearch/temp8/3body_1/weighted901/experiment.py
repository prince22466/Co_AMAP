"""One capped trial, no pressure recovery. See PLAN and model.py."""
from model import *
import json,sys,time,os
from pathlib import Path
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from transfer_patch import serialize,verify
from decimal import Decimal
from collections import Counter
import pandas as pd

clk=time.process_time
OUT=None
counts={'lp':0,'milp':0}
def dump(x): return json.dumps(x,default=lambda a:a.item(),allow_nan=False,sort_keys=True)
def save(file,x): (OUT/file).write_text(dump(x)+'\n')
def note(x):
    with (OUT/'events.jsonl').open('a')as f:f.write(dump(dict(cpu=clk(),**x))+'\n')
    print(round(clk(),2),dump(x),flush=True)
def encode(a):return [list(e) for e in sorted(a.items())]
def fingerprint(a):return tuple(sorted(a.items()))
def slack_lp(m,a,kind):
    assert counts['lp']<109
    counts['lp']+=1
    t=clk()
    A,b,owners=m.numeric(a,dict(diagnostic=0,unbounded=0,relaxed=1,sufficient=-1)[kind])
    bnd=[(None,None)]*len(m.bound) if kind=='unbounded' else [(-z/m.rhs_scale,z/m.rhs_scale) for z in m.bound]
    bnd.append((None,None))
    res=linprog(np.r_[np.zeros(3*m.n),1.],A_ub=A,b_ub=b,bounds=bnd,method='highs-ds',
            options=dict(time_limit=2.,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    rec=dict(kind=kind,assignment=encode(a),lp=counts['lp'],status=int(res.status),cpu=clk()-t,rows=A.shape[0])
    if not res.success:rec['message']=res.message;return rec,None,None
    v=res.x
    rec.update(sigma=float(v[-1]),numerical_residual=float(max(0,(A@v-b).max())),peak_xy=float(abs(v[:-1].reshape(-1,3)[:,:2]).max()),peak_yaw=float(abs(v[:-1].reshape(-1,3)[:,2]).max()))
    cut=None
    if kind=='relaxed':
        weights={idx:round(-v*S) for idx,v in enumerate(res.ineqlin.marginals) if -v*S>.5}
        weights={k:int(z)for k,z in weights.items() if z>0}
        D,caps,w=m.cut(a,weights)
        new=[k for k in a if k in w]
        rec.update(weights=encode(weights),D_star=str(D),bound=D/(m.K*sum(weights.values())),
          checks=len(w),new_labels=new,demand=sum(len(v)for v in caps.values()),
          covered_by_one=sum(max(v)>=D for v in caps.values()),
          max_cap_ratio=(max([max(v) for v in caps.values()]+[0])/D if D>0 else None),
          capacity_digest=sha(dump(encode(caps)).encode()))
        if D>0:cut=D,caps,w
    return rec,m.xyz+v[:-1].reshape(-1,3),cut

def preference(m,k,h):
    return max(0,-m.menu[k][h]['gap']/m.K)
def choose(m,cuts,visited):
    ids=sorted(set(k for d,cs,w in cuts for k in cs)|set(k for a in visited for k in a))
    if not ids:return None,dict(status='no-repair-label')
    assert counts['milp']<40
    counts['milp']+=1;t=clk()
    keys=[(k,h)for k in ids for h in range(len(m.menu[k]))];loc={p:i for i,p in enumerate(keys)}
    # Cap q changes. The secondary objective cannot outweigh a single change.
    cost=[0. if not h else 1.+.001*preference(m,k,h)+1e-10*idx/len(keys)for idx,(k,h) in enumerate(keys)]
    rows=[];cols=[];coeff=[];lo=[];hi=[]
    def add(seq,l,h):
        for p,c in seq:
            if c:rows.append(len(lo));cols.append(loc[p]);coeff.append(c)
        lo.append(l);hi.append(h)
    for k in ids:add([((k,h),1.)for h in range(len(m.menu[k]))],1.,1.)
    add([(p,1.)for p in keys if p[1]],1.,float(m.q))
    for D,caps,_ in cuts:
        # Nonnegative one-hot terms can be capped at the RHS.
        add([((k,h),min(1.,a/D))for k,val in caps.items()for h,a in enumerate(val)],1.-1e-9,np.inf)
    for a in visited:
        # Only needed for previously tested, uncertified relaxation survivors.
        add([((k,a.get(k,0)),1.)for k in ids],-np.inf,float(len(ids)-1))
    A=coo_matrix((coeff,(rows,cols)),shape=(len(lo),len(keys))).tocsr()
    r=milp(cost,integrality=np.ones(len(keys)),bounds=Bounds(0,1),constraints=LinearConstraint(A,lo,hi),
        options=dict(time_limit=.6,node_limit=512,mip_rel_gap=0.))
    rec=dict(milp=counts['milp'],status=int(r.status),cpu=clk()-t,nvars=len(keys),rows=A.shape[0],
       nodes=r.mip_node_count,message=r.message)
    if not r.success:return None,rec
    vals={k:[h for h in range(len(m.menu[k])) if r.x[loc[k,h]]>.5]for k in ids}
    if not all(len(v)==1 for v in vals.values()):rec['bad']='not integral';return None,rec
    a={k:v[0]for k,v in vals.items() if v[0]}
    if not 0<len(a)<=m.q or any(a==p for p in visited):rec['bad']='repeat/budget';return None,rec
    ok=[sum(x[a.get(k,0)] for k,x in caps.items())>=D for D,caps,_ in cuts]
    rec['exact_pay']=all(ok)
    if not all(ok):rec['bad']='underpaid';return None,rec
    return a,rec

def control_list(m,w):
    rank=sorted(m.eligible,key=lambda k:(-w.get(k,0),min(preference(m,k,h)for h in range(1,len(m.menu[k]))),k))
    out=[]
    for q in range(1,min(m.q,len(rank))+1):
        for name in ['native','pivot']:
            a={k:min(range(1,len(m.menu[k])),key=lambda h:(m.menu[k][h]['kind']!=name,preference(m,k,h),h)) for k in rank[:q]}
            if not any(a==p for p in out):out.append(a)
    return out,rank

def half(t,x,y):
    return .5*(abs(x*math.cos(t)+y*math.sin(t))+abs(y*math.cos(t)-x*math.sin(t)))
def actual(m,a,p,old=False):
    # Return linear position inequalities at fixed actual bearings.
    row=[];col=[];v=[];rhs=[];kind=[]
    def add(co,b,role):
        for j,c in co:row.append(len(rhs));col.append(j);v.append(c)
        rhs.append(b);kind.append(role)
    for k,(i,j) in enumerate(m.ij):
        for h in ([a[k],0] if old and k in a else [a.get(k,0)]):
            x,y=[z/U for z in m.menu[k][h]['n']]
            H=half(p[i,2],x,y)+half(p[j,2],x,y)
            sg=-1 if old and k in a and h==0 else 1
            add(((2*i,-sg*x),(2*i+1,-sg*y),(2*j,sg*x),(2*j+1,sg*y)), -sg*H,sg)
    for i in range(m.n):
        hh=half(p[i,2],1,0)
        for colid in (2*i,2*i+1):
            for sg in (-1,1):add(((colid,sg),),float(m.w)/2-hh,1)
    return coo_matrix((v,(row,col)),shape=(len(rhs),2*m.n)).tocsr(),np.array(rhs),np.array(kind)
def fixed(m,a,p):
    assert counts['lp']<109
    counts['lp']+=1;t=clk()
    A,b,kind=actual(m,a,p,True)
    from scipy.sparse import hstack
    # Maximize uniform clearance of active labels in the fixed box.
    A=hstack((A,np.ones((A.shape[0],1))),format='csr')
    b=b-np.where(kind<0,1.01e-5,2.1e-8)
    d=float(m.d)-1e-11
    bd=[(x-d,x+d)for x in m.xyz[:,:2].ravel()]+[(None,None)]
    r=linprog(np.r_[np.zeros(2*m.n),-1.],A_ub=A,b_ub=b,bounds=bd,method='highs-ds',
          options=dict(time_limit=2.,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    rec=dict(kind='exact_centers',status=int(r.status),cpu=clk()-t,lp=counts['lp'])
    if not r.success:rec['message']=r.message;return rec,None
    rec['excess_clearance']=float(r.x[-1])
    if r.x[-1]<0:return rec,None
    return rec,np.c_[r.x[:-1].reshape(-1,2),p[:,2]]

def route_geometry(m,a,pairs):
    p=np.asarray(pairs,dtype=np.longdouble)
    assert len(p)==m.n
    # Form every vertex; independent four-axis SAT including distant pairs.
    z=np.exp(np.clongdouble(1j)*p[:,2])
    c=p[:,0]+np.clongdouble(1j)*p[:,1]
    vertex=c[:,None]+z[:,None]*np.array([.5+.5j,.5-.5j,-.5-.5j,-.5+.5j],dtype=np.clongdouble)
    n=m.n;i,j=np.triu_indices(n,1);gap=np.full(len(i),-np.inf,dtype=np.longdouble)
    for u in (z[i],1j*z[i],z[j],1j*z[j]):
        t=(vertex[i]*u.conj()[:,None]).real;q=(vertex[j]*u.conj()[:,None]).real
        gap=np.maximum(gap,np.maximum(t.min(1)-q.max(1),q.min(1)-t.max(1)))
    i,j=np.array(m.ij).T
    def margins(ix,choices):
        u=np.array([complex(*m.menu[k][choices.get(k,0)]['n'])for k in ix],dtype=np.clongdouble)/U
        return (vertex[i[ix]]*u.conj()[:,None]).real.min(1)-(vertex[j[ix]]*u.conj()[:,None]).real.max(1)
    good=margins(np.arange(len(i)),a)
    miss=-margins(np.array(sorted(a)),{})
    wall=np.longdouble(str(float(m.w)))/2-max(abs(vertex.real).max(),abs(vertex.imag).max())
    delta=abs(p-np.array([[np.longdouble(str(float(v)))for v in pt]for pt in m.p]))
    dx=float(delta[:,:2].max());da=float(delta[:,2].max())
    ok=gap.min()>1e-9 and min(good.min(),wall)>=2e-8 and miss.min()>=1e-5 and dx<=float(m.d)+1e-13 and da<=float(m.rho)+1e-13
    return dict(valid=bool(ok),pairs=len(gap),clearance=float(gap.min()),selected=float(good.min()),wall=float(wall),old_miss=float(miss.min()),max_xy=dx,max_yaw=da)
def byte_check(m,a,bb):
    v=verify(bb,m.n)
    geom={}
    for route in v:
        raw=list(csv.DictReader(io.StringIO(bb.decode()))) if route=='decimal' else pd.read_csv(io.BytesIO(bb),float_precision=None if route=='default' else route).astype(str).to_dict('records')
        rr=[[q[k]for k in ('x','y','angle')] for q in raw]
        geom[route]=route_geometry(m,a,rr)
        if any(abs(F(t)-v0)>b for txyz,vxyz in zip(rr,m.p)for t,v0,b in zip(txyz,vxyz,[m.d,m.d,m.rho])):geom[route]['valid']=False
    ok=all(u['reason']=='ok' and F(u['side'])<=m.w for u in v.values())and all(g['valid'] for g in geom.values())
    return dict(sha=sha(bb),v20=v,physical=geom,ok=ok)

def survivor(m,a,p,outtag):
    check,u,_=slack_lp(m,a,'sufficient');rec={'constructive':check}
    if u is None:return rec,'constructive-status'
    ps=[p,u];defects=[]
    for q in ps:
        A,b,_=actual(m,a,q)
        defects.append(float((A@q[:,:2].ravel()-b).max()))
    rec['max_exact_defects']=defects
    q=ps[int(np.argmin(defects))].copy()
    if m.rho:q[:,2]=m.xyz[:,2]+np.clip(q[:,2]-m.xyz[:,2],-float(m.rho)+1e-11,float(m.rho)-1e-11)
    opt,p=fixed(m,a,q);rec['hard']=opt
    if opt['status']!=0:return rec,'hard-status'
    if p is None:return rec,None
    fn=outtag+'.csv';bb=serialize(p);(OUT/fn).write_bytes(bb)
    audit=byte_check(m,a,bb)
    rec.update(file=fn,byte_check=audit)
    return rec,'verified' if audit['ok'] else None

def fixture(m):
    # Check the two analytical legal 2x2 / 3x3 endpoints independently.
    *_,witness=dimensions(m.label)
    selected=[(1,2)] if m.label=='A' else [(2,3),(4,5)]
    a={m.lookup[e]:1 for e in selected}
    n=m.n;pt=np.zeros((n,3))
    pt[:,:2]=np.array(witness)-(0.5 if n==4 else 1.)
    A,b,_=actual(m,a,pt)
    err=float((A@pt[:,:2].ravel()-b).max())
    assert err<=1e-10 and abs(pt-m.xyz).max()<=1.3
    return dict(analytic_selected=encode(a),analytical_max_excess=err,solutions=witness)
def cusp():
    # Project onto the x-wall at zero bearing and both signed yaw extremes.
    A=corners((Q,0),(U,0),YAW)
    assert set(A)=={(S//2,S//2),(S//2,-S//2)}
    table=[]
    for t in [-.004,-.002,0,.002,.004]:
        h=.5*(abs(math.cos(t))+abs(math.sin(t)))
        val=max((a+t*b)/S for a,b in A)
        assert abs(val-h)<=R/S
        table.append([t,val,h,abs(val-h)])
    return dict(affines=A,checks=table,guard=R/S)

def trial(m):
    name=m.label
    rec={'model':m.describe(),'probes':[]}
    if name!='real':rec['analytic']=fixture(m)
    note(dict(model=rec['model'],case=name))
    if name=='real':
        for mode in ('diagnostic','unbounded'):
            r,p,_=slack_lp(m,{},mode);rec['probes'].append(r)
            note(dict(probe=r))
            if r['status']!=0:
                rec['stop']='diagnostic-status';return rec
    root,p,cut=slack_lp(m,{},'relaxed');rec['root']=root
    save(name+'_root.json',rec)
    note(dict(root_sigma=root.get('sigma'),Dstar=root.get('bound'),case=name))
    if cut is None or not m.eligible:
        rec['stop']='no-certified-cut-or-alternative';return rec
    cuts=[cut];ctrl,rank=control_list(m,cut[2]); rec['root_priority']=rank[:m.q]
    rec['arms']={t:dict(history=[],survivors=0,stop=None) for t in ('treatment','control')}
    cap=24 if name=='real' else 8
    for i in range(cap):
        for arm,state in rec['arms'].items():
            if state['stop']:continue
            if clk()>144.:
                state['stop']='whole-budget';continue
            vis=[dict(x['relaxed']['assignment'])for x in state['history']if 'relaxed'in x]
            row={}
            if arm=='treatment':
                a,master=choose(m,cuts,vis);row['master']=master
                if a is None:
                    state['stop']='master-stop';state['master_end']=master
                    note(dict(case=name,arm=arm,stop=master));continue
            else:
                if i>=len(ctrl):state['stop']='control-exhausted';continue
                a=ctrl[i]
            assert a not in vis and len(a)<=m.q
            rr,p,ck=slack_lp(m,a,'relaxed');row['relaxed']=rr
            state['history'].append(row)
            if ck is not None:
                if arm=='treatment':cuts.append(ck)
            elif p is None or rr['sigma']>1e-9:
                state['stop']='unproved-status-or-cut'
            else:
                state['survivors']+=1
                row['survivor'],stop=survivor(m,a,p,f'{name}_{arm}_{i}')
                if stop:state['stop']=stop
                elif state['survivors']>=2:state['stop']='two-survivors'
            save(name+'.json',rec)
            note(dict(case=name,arm=arm,k=i,n=len(a),sigma=rr.get('sigma'),Dstar=rr.get('bound'),new=rr.get('new_labels'),stop=state['stop']))
    for s in rec['arms'].values():
        if s['stop'] is None:s['stop']='assignment-cap'
    return rec
if __name__=='__main__':
    src=Path(sys.argv[1]);OUT=Path(sys.argv[2])
    pre=dict(board=BOARD,plan=sha(Path(__file__).with_name('PLAN.md').read_bytes()),cusp=cusp())
    save('cusp.json',pre)
    for label in ('A','B'):
        m=Model(label);q=trial(m);save(label+'.json',q)
        assert q['arms']['treatment']['stop']=='verified'
        if label=='A':assert any(r['relaxed'].get('new_labels') for r in q['arms']['treatment']['history'])
        if label=='B':assert len(q['arms']['treatment']['history'][-1]['relaxed']['assignment'])==2
        note(dict(fixture=label,success=True,counters=counts))
    b=source(src);v=verify(b,901)
    assert all(t['reason']=='ok' for t in v.values())
    pre.update(source=SOURCE,group=sha(b),bytes=len(b),routes=v,precheck_cpu=clk(),precheck_counters=counts.copy())
    save('precheck.json',pre)
    m=Model('real',b);rec=trial(m);save('real.json',rec)
    note(dict(complete=True,counts=counts))
