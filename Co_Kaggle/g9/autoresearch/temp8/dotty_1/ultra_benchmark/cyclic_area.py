"""Alternate which wall is compressed, controlling area independently of box shape."""
import argparse,hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from autoresearch.common.geometry import groups,save_candidates
from autoresearch.common.score_official import verify
from autoresearch.temp8.dotty_1.vacancy_relax import residual,repair_fixed_axis,repair_uniform
from autoresearch.temp8.dotty_1.ultra_benchmark.disjunctive import multiroute
from autoresearch.temp8.dotty_1.ultra_benchmark.connected import change
PAD=2e-8
ARMS=('square','box_only','shape_only','coupled')
LOG_ASPECT=(.129,.077,-.107,-.050,.110,.050,-.075,-.028,0.,0.)
SHAPE=(0.,.040,.095,-.058,-.077,.080,.045,-.022,0.,0.)
def objective(v,aspect,shape,floor,weight=.13):
    p=v[:-1].reshape(-1,3)
    z=v[-1]
    wall=np.exp(z+np.array([.5,-.5])*aspect)
    hl=.5*np.exp(shape);hw=.5*np.exp(-shape)
    xy,a=p[:,:2],p[:,2]
    c,s=np.cos(a),np.sin(a)
    cx,sx=abs(c),abs(s)
    cprime,sprime=-s*np.sign(c),c*np.sign(s)
    flex=np.column_stack((hl*cx+hw*sx,hl*sx+hw*cx))
    d_h=np.column_stack((hl*cprime+hw*sprime,hl*sprime+hw*cprime))
    low=np.maximum(0.,flex+PAD-xy)
    high=np.maximum(0.,flex+PAD+xy-wall)
    f=np.sum(low**2+high**2)
    g_a=2*np.sum((low+high)*d_h,axis=1)
    g_x=2*(high-low)
    e=weight*(z-floor)
    g_z=-2*np.dot(high.sum(0),wall)+weight
    p_hi=float(np.max(np.maximum(low,high)))
    near=cKDTree(xy).query_pairs(2.03,output_type='ndarray')
    # Given the experiment's max |shape|=.095, two circumradii < 1.43.
    if not len(near):return float(f+e),np.r_[np.c_[g_x,g_a].ravel(),g_z],float(f),p_hi
    i,j=near.T
    u=np.c_[c,s]
    w=np.c_[-s,c]
    d=xy[j]-xy[i]
    U=np.stack((u[i],w[i],u[j],w[j]),axis=1)
    J=np.stack((w[i],-u[i],w[j],-u[j]),axis=1)
    pr=np.einsum('pi,pki->pk',d,U)
    dc=a[j]-a[i];C=np.cos(dc);S=np.sin(dc)
    CA,SA=abs(C),abs(S)
    ht=np.stack((hl[i]+hl[j]*CA+hw[j]*SA,hw[i]+hl[j]*SA+hw[j]*CA,
                 hl[j]+hl[i]*CA+hw[i]*SA,hw[j]+hl[i]*SA+hw[i]*CA),axis=1)+PAD
    gap=ht-abs(pr)
    k=gap.argmin(1); ix=np.arange(len(k))
    p=np.maximum(0.,gap[ix,k])
    pg=2*p
    aS=C*np.sign(S);aC=-S*np.sign(C)
    gh=np.stack((hl[j]*aC+hw[j]*aS,hl[j]*aS+hw[j]*aC,
                 hl[i]*aC+hw[i]*aS,hl[i]*aS+hw[i]*aC),axis=1)[ix,k]
    sv=pg*np.sign(pr[ix,k])
    dp=-sv[:,None]*U[ix,k]
    dp_rot=-sv*np.einsum('pi,pi->p',d,J[ix,k])
    n=len(xy)
    for m in (0,1):
        g_x[:,m]+=np.bincount(j,weights=dp[:,m],minlength=n)-np.bincount(i,weights=dp[:,m],minlength=n)
    g_a+=np.bincount(i,weights=-pg*gh+np.where(k<2,dp_rot,0.),minlength=n)
    g_a+=np.bincount(j,weights=pg*gh+np.where(k>=2,dp_rot,0.),minlength=n)
    f+=np.dot(p,p)
    return float(f+e),np.r_[np.c_[g_x,g_a].ravel(),g_z],float(f),max(p_hi,float(p.max()))
def control_gradient():
    rng=np.random.default_rng(411)
    m=np.c_[rng.uniform(.4,2.1,(8,2)),rng.uniform(-1,1,8)]
    p=np.r_[m.ravel(),np.log(2.45)]
    D=rng.normal(size=len(p));shape=rng.uniform(-.08,.08,len(m))
    H=1e-7
    f=lambda w:objective(w,.13,shape,np.log(2.4))
    err=abs((f(p+H*D)[0]-f(p-H*D)[0])/(2*H)-D@f(p)[1])
    assert err<1e-7,err
    F,g,_=residual(m.ravel(),2.45)
    _,g2,F2,_=objective(p,0.,np.zeros(len(m)),np.log(2.45))
    assert abs(F-F2)<1e-11 and np.max(abs(g-g2[:-1]))<1e-11
    return dict(angle_rect_area_jacobian_max_directional_error=err,rigid_square_loss=F)
def seed(n,trial):
    rng=np.random.default_rng(55143+97*trial+n)
    if n==5:
        if trial>=7:
            # Easier recovery with a center site omitted from the hard 2x3 starts.
            # The flanks are not given exact optimum centers and are deliberately overlapping.
            g=np.array([[.46,.50],[.62,2.24],[2.35,.61],[2.13,2.26],[1.24,1.31]])
            g+=rng.normal(0,.15,g.shape)
            a=rng.uniform(-.27,.27,5);a[-1]=rng.uniform(.24,.57)
            return np.c_[g,a],np.array([2.83,2.83])
        g=np.array([[0,0],[1,0],[0,1],[1,1],[0,2]],float)
        if trial%3==1:g[-1]=[1,2]
        if trial%3==2:g[-1]=[.45,2]
        g+=.51
        dims=np.array([2.02,3.02])
        g+=rng.normal(0,.15+.04*(trial%4),g.shape)
        a=rng.normal(0,.16,len(g))
        return np.c_[g,a],dims
    if n!=56:raise ValueError(n)
    w=7 if trial%2==0 else 8
    g=np.array([(i,j) for i in range(w) for j in range(8)],float)
    if w==8:
        ix=np.array([i*8+((i*3+trial)%8) for i in range(8)])
        if trial%3==0:ix=rng.choice(64,8,replace=False)
        elif trial%3==1:ix=np.array([0,8,7,15,48,56,55,63])
        g=np.delete(g,ix,axis=0)
    if trial%4>=2:
        g=g[:,::-1]
        dims=np.array([8.,w])
    else:dims=np.array([w,8.])
    g+=.5
    noise=.018+.024*(trial%3)
    return np.c_[g+rng.normal(0,noise,g.shape),rng.normal(0,.06+noise,len(g))],dims
def stage(q,wall,rho,eps,A,steps):
    lower=np.log(A)
    v0=np.r_[q.ravel(),np.clip(np.log(np.sqrt(np.prod(wall))),lower,lower+.065)]
    M0=np.exp(v0[-1]+np.array([rho,-rho])*.5)
    v0[:-1].reshape(-1,3)[:,:2]*=M0/wall
    limits=[(None,None)]*(len(v0)-1)+[(lower,lower+.065)]
    result=minimize(lambda v:objective(v,rho,eps,lower)[:2],v0,
                    method='L-BFGS-B',jac=True,bounds=limits,
                    options={'maxiter':steps,'gtol':4e-10,'ftol':2e-16,'maxls':32})
    geom=result.x[:-1].reshape(-1,3)
    new=np.exp(result.x[-1]+np.array([rho,-rho])*.5)
    _,_,soft,peak=objective(result.x,rho,eps,lower)
    return geom,new,dict(geom_mean=float(np.sqrt(np.prod(new))),width=float(new[0]),height=float(new[1]),
                          area=float(np.prod(new)),soft=soft,peak=peak,it=int(result.nit),shape=np.max(np.abs(eps)).item())
def run(job):
    n,t,arm=job
    p,bb=seed(n,t);q=p.copy();wall=bb.copy()
    # Coherent travel through neighboring regions, not independent shrinkage.
    coords=(p[:,:2]-.5*bb)/(bb/2.)
    s=-1. if bb[0]<bb[1] else 1.
    phase0=.85*(t%3)
    area_floor=(2.76,2.71,2.685,2.69,2.675,2.68,2.686,2.692,2.695,2.700) if n==5 else (8.022,7.991,7.972,7.948,7.954,7.948,7.965,7.971,7.972,7.985)
    trace=[]
    steps=380 if n==5 else 320
    for i,(rho,C,A) in enumerate(zip(LOG_ASPECT,SHAPE,area_floor,strict=True)):
        if arm not in ('box_only','coupled'):rho=0.
        else:rho*=s
        if arm not in ('shape_only','coupled'):C=0.
        field=np.cos(np.pi*(.48*coords[:,0]+.68*coords[:,1])+.78*i+phase0)
        eps=C*field
        q,wall,st=stage(q,wall,rho,eps,A,steps if i<9 else 2*steps)
        st.update(rho=rho,last_box_floor=A,topology=change(p,q))
        trace.append(st)
    assert final_unperturbed(trace)
    # Exact repair by an independent frozen-axis LP, or safe uniform expansion.
    r,L=repair_fixed_axis(q)
    r2,L2=repair_uniform(q)
    if L is None or (L2 is not None and L2<L):r,L=r2,L2
    exact=multiroute(r) if L is not None else {}
    cert=max(float(v['side']) for v in exact.values()) if exact and all(v['side'] for v in exact.values()) else None
    d=dict(n=n,trial=t,arm=arm,bbox=L,exact=cert,parsers=exact,trace=trace,final_geometry=change(p,r))
    return d,r
def final_unperturbed(trace):
    return trace[-1]['rho']==0. and trace[-1]['shape']==0.
def main():
    pa=argparse.ArgumentParser(description=__doc__);pa.add_argument('baseline',type=Path);pa.add_argument('out',type=Path);pa.add_argument('--trials',type=int,default=10)
    a=pa.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    threshold=8.
    r56=next((x for n,x in groups(a.baseline) if n==56),None)
    if r56 is not None:threshold=float(verify((56,r56))[2])
    report=dict(baseline_sha256=hashlib.sha256(a.baseline.read_bytes()).hexdigest(),
                control_known_upper=float(2+np.sqrt(.5)),control_cutoff=2.715,
                n56_baseline=threshold,gradient_check=control_gradient(),control=[],runs=[])
    best={};best5={}
    def write():
        (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    def export(name,q):
        save_candidates(a.out/name,{len(q):[[format(float(v),'.17g') for v in row] for row in q]})
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,q in pool.map(run,[(5,t,m) for t in range(11) for m in ARMS]):
            report['control'].append(record)
            k=record['arm'];val=record['exact']
            if val is not None and val<best5.get(k,99.):
                best5[k]=val
                export(f'control_{k}.csv',q)
        report['control_best']=best5
        report['control_tiers']={'hard_row_layout_trial_range':[0,6], 'center_site_supplied_but_no_witness_pose_range':[7,10]}
        print('control:',best5,flush=True)
        write()
        if not any(best5.get(m,99.)<2.715 for m in ('coupled','box_only','shape_only')):
            print('control gate stopped real experiment',flush=True)
            return
        for record,q in pool.map(run,[(56,t,m) for t in range(a.trials) for m in ARMS]):
            report['runs'].append(record)
            k=record['arm'];val=record['exact']
            if val is not None and val<best.get(k,99.):
                best[k]=val
                export(f'best_{k}.csv',q)
            print(record['trial'],k,val,record['trace'][-1]['soft'],flush=True)
            report['n56_best']=best
            write()
        if best and min(best.values())<threshold-1e-8:
            best_name=min(best,key=best.get)
            (a.out/'offer_56.csv').write_bytes((a.out/f'best_{best_name}.csv').read_bytes())
if __name__=='__main__':main()
