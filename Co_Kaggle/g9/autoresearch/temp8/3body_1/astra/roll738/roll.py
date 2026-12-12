"""32e310b3: release backing layers around the opposed upright tip rolls."""
from inventory import *
import subprocess, ctypes as C, warnings
from scipy.optimize import linprog, minimize
from scipy.sparse import coo_matrix
from screen import ctr
from solver import Sym, fixed
from slp import local

T=27.672
INC=DD('27.673041202482')
ANGLE=(4,8,12,16)

def backing(p,inv,sense):
    # Three additional contact layers, propagating away from the train.
    normal=np.asarray(inv['normal'])
    axial=abs(np.sin(2*p[:,2]))<1e-6
    transfer=np.zeros(len(p))
    sets=[]
    for f in inv['flanks']:
        front=np.array(f['tips'],dtype=int)
        layers=[front.tolist()]
        for _ in range(3):
            d=p[:,None,:2]-p[front,:2]
            touch=np.abs(np.linalg.norm(d,axis=2)-1)<1e-5
            back=(d@normal)*f['sign']>.5
            front=np.where(axial & (touch&back).any(axis=1))[0]
            layers.append(front.tolist())
        for depth,indices in enumerate(layers):
            assert not transfer[indices].any()
            transfer[indices]=(1-depth/4)*f['sign']*sense
        sets.append(layers)
    return sets,transfer

def measure(q,L):
    i,j=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray').T
    u,h=separating_axes(q,i,j)
    pen=np.maximum(0,h-(u*(q[i,:2]-q[j,:2])).sum(1))
    w=np.maximum(0,abs(q[:,:2])+half(q[:,2,None])-L/2)
    return dict(pen=float(pen.max()),wall=float(w.max()),peak=float(max(pen.max(),w.max())),
                clashes=int((pen>1e-8).sum()),outside=int((w>1e-8).sum()),
                sq=float(pen@pen+2*np.sum(w*w)),side=float(length(q)))

def move(q,L):
    # Fixed driven angle for this one minimax hinge step. Slack is explicitly
    # diagnostic: no sum of soft penetrations ever constitutes a legal packing.
    n=len(q);r=.39
    i,j=cKDTree(q[:,:2]).query_pairs(1.42+2*2**.5*r,output_type='ndarray').T
    u,h=separating_axes(q,i,j)
    gap=(u*(q[i,:2]-q[j,:2])).sum(1)-h
    keep=gap<2**.5*2*r+.0001
    i=i[keep];j=j[keep];u=u[keep];gap=gap[keep]
    k=len(i);m=2*n
    g=L/2-half(q[:,2,None])
    wall=np.stack([(g-q[:,:2]).ravel(),(g+q[:,:2]).ravel()]).ravel()
    rhs=np.r_[gap,wall]
    edges=np.flatnonzero(rhs<.16)
    ne=len(edges);na=len(rhs)
    # Variables are center offsets, their abs values, one slack per close
    # hinge, then maximum slack. Positive motion cost resolves flat ties.
    rr=np.r_[np.arange(k).repeat(4),k+np.arange(2*m),edges,
             (na+np.arange(ne)).repeat(2),(na+ne+np.arange(2*m)).repeat(2)]
    cc=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),np.tile(np.arange(m),2),2*m+np.arange(ne),
             np.c_[2*m+np.arange(ne),np.full(ne,2*m+ne)].ravel(),
             np.c_[np.tile(np.arange(m),2),m+np.tile(np.arange(m),2)].ravel()]
    vv=np.r_[np.c_[-u,u].ravel(),np.repeat([1.,-1.],m),-np.ones(ne),np.tile([1.,-1.],ne),
             np.c_[np.repeat([1.,-1.],m),-np.ones(2*m)].ravel()]
    A=coo_matrix((vv,(rr,cc)),shape=(na+ne+2*m,2*m+ne+1)).tocsr()
    c=np.r_[np.zeros(m),np.full(m,1e-5),np.full(ne,.003),1.]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res=linprog(c,A_ub=A,b_ub=np.r_[rhs,np.zeros(ne+2*m)],
                bounds=[(-r,r)]*m+[(0.,None)]*(m+ne+1),method='highs',
                options={'threads':1,'time_limit':1.6,'primal_feasibility_tolerance':1e-9})
    if not res.success:raise RuntimeError('No unplanned fallback: '+res.message)
    w=q.copy()
    w[:,:2]+=res.x[:m].reshape(n,2)
    return w,dict(peak_linear=float(res.x[-1]),l1=float(np.abs(res.x[:m]).sum()))

def press(q,L,goal,weight,lib,limit):
    # Real unmodified squares throughout. Hard cap on calls including line search.
    rec=[np.inf,q.copy(),0]
    class Stop(Exception):pass
    def fun(x):
        if rec[2]>=limit:raise Stop
        z=np.ascontiguousarray(x.reshape(-1,3))
        g=np.zeros_like(z);stats=np.zeros(2)
        v=lib.loss(len(z),z.ctypes.data,L,0,0.,g.ctypes.data,stats.ctypes.data)
        rec[2]+=1
        e=z[:,2]-goal
        v+=np.sum(weight*e*e);g[:,2]+=2*weight*e
        if v<rec[0]:rec[:2]=[v,z.copy()]
        return v,g.ravel()
    try:
        minimize(fun,q.ravel(),jac=True,method='L-BFGS-B',
            options=dict(maxiter=limit,maxfun=limit,maxls=24,gtol=1e-11,ftol=1e-17,maxcor=18))
    except Stop:pass
    return rec[1],rec[2]

def progress(q,orig,layers,transfer,inv):
    d=np.rad2deg(q[:,2]-orig[:,2])
    flank=[]
    for group in layers:
        tips=group[0];angled=d[tips]*np.sign(transfer[tips])
        flank.append(dict(tip_counts=len(tips),kept10=int((angled>=10).sum()),
            median_deg=float(np.median(angled)),max_deg=float(max(angled)),
            normal_saving=float(np.mean(1-np.cos(np.deg2rad(angled)))/np.sqrt(2))))
    return flank

def trial(orig,inv,record,roll,lib):
    # Pair same seed, box path, taper support, LP and SAT caps. Mirror the
    # handedness with the stair direction; oppose signs on opposite flanks.
    layers,transfer=backing(orig,inv,1 if record['mask']==0 else -1)
    q=orig.copy();hist=[]
    for a in ANGLE:
        frac=(1-np.cos(np.deg2rad(a)))/(1-np.cos(np.deg2rad(16)))
        L=float(length(orig)*(1-frac)+T*frac)
        goal=orig[:,2]+roll*transfer*np.deg2rad(a)
        used=transfer!=0
        q[used,2]=goal[used]
        drive=measure(q,L)
        q,lp=move(q,L)
        before=measure(q,L)
        q,k=press(q,L,goal,.004*transfer**4,lib,120)
        anchored=measure(q,L)
        retention=progress(q,orig,layers,transfer,inv)
        q,j=press(q,L,goal,np.zeros(len(q)),lib,165)
        after=measure(q,L)
        last=progress(q,orig,layers,transfer,inv)
        hist.append(dict(roll_deg=a*roll,L=L,initial=drive,lp=lp,slipped=before,anchored=anchored,
            anchor_tips=retention,free=after,free_tips=last,eval=[k,j]))
    compact=all(2*b['kept10']>=b['tip_counts'] for b in last)
    passed=bool(roll and compact and after['peak']<=.003)
    direct=bool(after['peak']<1e-9 and after['side']<float(INC)-2e-6)
    return q,dict(layers=layers,roll=bool(roll),stages=hist,retained=compact,gate=passed,direct=direct)

def finish(q,o,name):
    s=Sym(q,np.arange(len(q)),False)
    w=fixed(ctr(q),s,.4)
    if w is None:return dict(status='one free fixed-bearing LP failed')
    trail=[float(length(w))]
    for a in [.016]*3+[.008]*3+[.004]*3+[.001]*3+[.0003]*2+[.0001,.00003]:
        r=local(ctr(w),s,a)
        if r is not None and length(r)<length(w):w=r
        trail.append(float(length(w)))
    result=verified(o,name+'.csv',w)
    result['trail']=trail
    result['improves']=all(DD(v['side'])<INC for v in result['v20'].values())
    return result

def main(src,o):
    h=Path(__file__).resolve().parents[2]
    inv=json.loads((o/'inventory.json').read_text())
    assert inv['gate'] and len(inv['seeds'])==4
    for n in (148,149):assert sha(group(src,n))==inv['d%d'%n]['source_sha']
    kernel=h/'research_astra_solver/corner456/bevel.cpp'
    subprocess.run(['g++','-O3','-fPIC','-shared',str(kernel),'-o',str(o/'loss.so')],check=True)
    lib=C.CDLL(str((o/'loss.so').resolve()))
    D=C.c_double;I=C.c_int;A=C.c_void_p
    lib.loss.argtypes=[I,A,D,I,D,A,A];lib.loss.restype=D
    meta=dict(registration='32e310b3',box=T,incumbent=str(INC),kernel_sha=sha(kernel.read_bytes()),
              inventory_sha=sha((o/'inventory.json').read_bytes()),pairs=[])
    winners=[]
    for s in inv['seeds']:
        raw=(o/s['file']).read_bytes()
        assert sha(raw)==s['sha256']
        data=list(csv.DictReader(io.StringIO(raw.decode())))
        p=ctr(np.array([[float(r[j]) for j in ('x','y','angle')] for r in data]))
        assert len(p)==738
        k=s['swap'];where=s['file'][4:6];pair=dict(seed=where)
        coords={};qual=[]
        for name,val in [('no_roll',0),('roll',1)]:
            q,z=trial(p,inv['inventory'][k],s,val,lib)
            coords[name]=q
            pair[name]=z
            if z['direct'] or z['gate']:qual.append(z['stages'][-1]['free']['peak'])
            print(where,name,'peak',z['stages'][-1]['free']['peak'],
                  'tip counts',[v['kept10'] for v in z['stages'][-1]['free_tips']],time.process_time())
        np.savez_compressed(o/('screen'+where+'.npz'),**coords)
        if qual:winners.append((min(qual),where,coords))
        meta['pairs'].append(pair)
        (o/'result.json').write_text(json.dumps(meta,indent=2)+'\n')
    meta['gate']=bool(winners)
    if winners:
        _,where,coords=min(winners,key=lambda x:(x[0],x[1]))
        meta['final_pair']=where
        meta['finish']={k:finish(q,o,where+'_'+k) for k,q in coords.items()}
    meta['cpu']=time.process_time()
    (o/'result.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('gate',bool(winners),'CPU',meta['cpu'])

if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
