"""One presolved IPM screen. No new shape, width or movement privileges."""
from reduce901 import *
import experiment as old
import scipy.optimize as scipyopt
import json,time,sys
from transfer_patch import verify
from experiment import encode, dump, save, note, counts
clk=time.process_time

def ipm_lp(*args,**kwargs):
    assert counts['lp']<=74
    kwargs['method']='highs-ipm'
    kwargs['options']=dict(presolve=True,time_limit=2.,dual_feasibility_tolerance=1e-9,
        primal_feasibility_tolerance=1e-9,ipm_optimality_tolerance=1e-9)
    return scipyopt.linprog(*args,**kwargs)
def master(*args,**kwargs):
    assert counts['milp']<=24
    return scipyopt.milp(*args,**kwargs)
def pressure(m,a,kind,full=False):
    counts['lp']+=1
    t=clk();z=Reduction(m,a,kind,full)
    db=m.bound
    bd=[(None,None)if kind=='unbounded'else(-db[k]/m.rhs_scale,db[k]/m.rhs_scale)for k in z.live]+[(None,None)]
    t0=clk()
    r=ipm_lp(np.r_[np.zeros(len(z.live)),1.],A_ub=z.A,b_ub=z.b,bounds=bd)
    rc=dict(lp=counts['lp'],kind=kind,assignment=encode(a),unreduced=full,status=int(r.status),msg=r.message,
        structure=z.brief(),compile=t0-t,lp_cpu=clk()-t0,iterations=int(r.get('nit') or 0),crossover=int(r.get('crossover_nit') or 0))
    if not r.success:return rc,None,None
    x=z.expand(r.x)
    err=max(0.,float((z.A0@x-z.b0).max()))
    vel=x[:-1].reshape(-1,3)
    xy=float(abs(vel[:,:2]).max());yaw=float(abs(vel[:,2]).max())
    rc.update(sigma=float(x[-1]),residual=err,peak_xy=xy,peak_yaw=yaw)
    # Store every tested diagnostic/necessary vector, not a scored layout.
    np.save(old.OUT/('lp_%02d.npy'%counts['lp']),x,allow_pickle=False)
    if err>1e-8 or (kind!='unbounded'and max(xy-float(m.d),yaw-float(m.rho))>1e-8):
        rc['status']='unverified expansion';return rc,None,None
    cut=None
    if kind=='relaxed':
        lam={k:int(round(-v*S))for k,v in enumerate(r.ineqlin.marginals)if -v*S>.5}
        weights,den=z.lift(lam)
        D,caps,w=m.cut(a,weights)
        new=[k for k in a if k in w]
        rc.update(raw_weights=encode(lam),weights=encode(weights),lift_den=den,D_star=str(D),
             bound=D/(m.K*sum(weights.values())),checks=len(w),new_labels=new,
             covered_by_one=sum(max(v)>=D for v in caps.values()),
             max_cap_ratio=max([max(v)for v in caps.values()]+[0])/D if D>0 else None,
             capacity_digest=sha(dump(encode(caps)).encode()))
        if D>0:cut=D,caps,w
    return rc,m.xyz+vel,cut
def checks():
    prior()
    cr=dict(board=BOARD2,previous_manifest=MANIFEST,plan=sha(Path(__file__).with_name('PLAN.md').read_bytes()),fixtures={})
    m=pair_toy()
    for kind in ('diagnostic','unbounded','relaxed','sufficient'):
        expected=(F('.01')-polar(kind)*4*F(R,S))/3
        f=[]
        for full in (True,False):
            q,p,cut=pressure(m,{},kind,full)
            f.append(q);cr['fixtures'][kind]=f;save('prerequisites.json',cr)
            assert q['status']==0 and abs(q['sigma']-float(expected))<=1e-8
            if kind=='relaxed':assert cut and abs(q['bound']-float(expected))<=1e-8
        assert abs(f[0]['sigma']-f[1]['sigma'])<=1e-8
        assert f[1]['structure']['eliminated']==2
    for name in ('A','B'):
        m=Model(name);s=json.loads((PREVIOUS/'out'/(name+'.json')).read_text())
        frozen=[s['root']]+[h['relaxed']for arm in s['arms'].values()for h in arm['history']]
        seen=set();fi=[]
        for row in frozen:
            a=dict(row['assignment']);key=old.fingerprint(a)
            if key in seen:continue
            seen.add(key)
            q,p,cut=pressure(m,a,'relaxed')
            fi.append(dict(probe=q,original_lp=row['lp'],original_sigma=row['sigma']))
            cr['fixtures'][name]=fi;save('prerequisites.json',cr)
            assert q['status']==0 and abs(q['sigma']-row['sigma'])<=1e-8
            if row['sigma']>0:assert cut and abs(q['bound']-row['sigma'])<=1e-8
        assert len(fi)==(3 if name=='A'else 4)
    assert counts==dict(lp=15,milp=0)
    note(dict(controls=True,counts=counts))
    return cr

def trial(m):
    # Same frozen branch selection as first packet. Stop on any unproved
    # diagnostic, cut or time status without extending the other arm.
    tr=dict(board=BOARD2,model=m.describe(),probes=[])
    def end(reason):
        tr.update(reason=reason,counts=counts.copy(),cpu=clk());save('real.json',tr)
        note(dict(end=reason,counts=counts));return tr
    for name in ('diagnostic','unbounded'):
        r,p,_=pressure(m,{},name);tr['probes'].append(r)
        save('real.json',tr);note(dict(probe=r))
        if r['status']!=0:return end(name+' status')
    root,p,cut=pressure(m,{},'relaxed');tr['root']=root
    save('real.json',tr);note(dict(sigma=root.get('sigma'),bound=root.get('bound'),loads=root.get('checks')))
    if cut is None or not m.eligible:return end('no-verified-root-or-alternative')
    ctrl,rank=old.control_list(m,cut[2]);tr['root_priority']=rank[:m.q]
    cuts=[cut];tr['arms']={t:dict(history=[],survivors=0,stop=None) for t in ('treatment','control')}
    for k in range(24):
        for arm,state in tr['arms'].items():
            if state['stop']:continue
            if clk()>123:return end('total CPU safety stop')
            visited=[dict(row['relaxed']['assignment'])for row in state['history']]
            row={}
            if arm=='treatment':
                a,master_info=old.choose(m,cuts,visited);row['master']=master_info
                if a is None:
                    state['master_stop']=master_info;state['stop']='master-stop'
                    return end('master-stop')
            else:
                if k>=len(ctrl):state['stop']='control-exhausted';continue
                a=ctrl[k]
            assert a not in visited and 1<=len(a)<=m.q
            rr,p,ck=pressure(m,a,'relaxed')
            row['relaxed']=rr
            state['history'].append(row)
            if ck is not None:
                if arm=='treatment':cuts.append(ck)
            elif p is None or rr['sigma']>1e-9:
                state['stop']='unproved-status-or-cut';return end('unproved-status-or-cut')
            else:
                if clk()>118:return end('endpoint CPU safety stop')
                state['survivors']+=1
                row['survivor'],stop=old.survivor(m,a,p,f'real_{arm}_{k}')
                if stop:state['stop']=stop
                elif state['survivors']>=2:state['stop']='two-survivors'
                if stop not in (None,'verified'):return end(stop)
            save('real.json',tr)
            note(dict(arm=arm,k=k,n=len(a),sigma=rr.get('sigma'),Dstar=rr.get('bound'),new=rr.get('new_labels'),stop=state['stop']))
    for s in tr['arms'].values():
        if s['stop'] is None:s['stop']='assignment-cap'
    return end('complete')
if __name__=='__main__':
    src=Path(sys.argv[1]);old.OUT=Path(sys.argv[2])
    old.slack_lp=pressure;old.linprog=ipm_lp;old.milp=master
    cr=checks()
    bb=source(src);v=verify(bb,901)
    assert v==json.loads((PREVIOUS/'out'/'precheck.json').read_text())['routes']
    cr.update(source=SOURCE,group=sha(bb),routes=v,cpu=clk());save('prerequisites.json',cr)
    model=Model('real',bb)
    trial(model)
