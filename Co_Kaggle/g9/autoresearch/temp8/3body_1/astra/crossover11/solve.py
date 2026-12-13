"""One global-topology control vs one whole-graph crossover. No starts/centers."""
from tokens11 import *
from scipy.optimize import Bounds, LinearConstraint, milp, linprog

PAD=1.5e-7
L=2*N
D=L+1
F=D+N
NV=F+len(PAIRS)
def projected(tok,h,ang):
    # Unit normal from the inherited owner's physical face at its chosen
    # bearing. The partner's orientation selects one of two exact supports.
    owner=tok[0]
    u=normal(tok,ang[h])
    return u,owner

def model(arms,global_mode):
    ang=np.array([p['bearings'] for p in arms])
    rr=[];rhs=[]
    for i in range(N):
        a,b=half(ang[:,i])
        for k in (0,1):
            row=np.zeros(NV);row[D+i]=b-a;row[2*i+k]=-1
            rr.append(row);rhs.append(-a-PAD)
            row=row.copy();row[2*i+k]=1;row[L]=-1
            rr.append(row);rhs.append(-a-PAD)
    for k,(i,j) in enumerate(PAIRS):
        for parent in (0,1):
            tok=arms[parent]['edge_codes'][k]
            assert tok[0] in (i,j)
            for h in (0,1):
                u,owner=projected(tok,h,ang)
                other=i+j-owner
                a,b=.5+half(ang[h,owner]-ang[:,other])
                # At 0.5 <= centers <= 3.5, this disables just the unselected
                # parent/owner branches; each pair keeps its exact active one.
                M=3*abs(u).sum()+max(a,b)+PAD+1e-6
                row=np.zeros(NV)
                row[2*i:2*i+2]=-u;row[2*j:2*j+2]=u
                row[D+other]=b-a
                row[D+owner]=M*(2*h-1);row[F+k]=M*(2*parent-1)
                rr.append(row);rhs.append(-a-PAD+M*(h+parent))
    A=np.array(rr);b=np.array(rhs)
    cons=[LinearConstraint(A,-np.inf,b)]
    if global_mode:
        B=np.zeros((len(PAIRS)-1,NV))
        B[:,F]=-1;B[:,F+1:]=np.eye(len(PAIRS)-1)
        cons.append(LinearConstraint(B,0.,0.))
    lo=np.r_[np.full(2*N,.5),np.sqrt(N),np.zeros(NV-D)]
    hi=np.r_[np.full(2*N,3.5),4.,np.ones(NV-D)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res=milp(np.eye(1,NV,L).ravel(),integrality=np.r_[np.zeros(D),np.ones(NV-D)],
             bounds=Bounds(lo,hi),constraints=cons,options=dict(time_limit=15.,node_limit=4096,
             mip_rel_gap=0.,threads=1,random_seed=11,mip_feasibility_tolerance=1e-9))
    return res

def exact_assignment(arms,y,z):
    # One new fixed-choice center LP, no big-M constraints.
    ang=np.array([p['bearings'] for p in arms])[y,np.arange(N)]
    rr=[];rhs=[]
    for i in range(N):
        a=half(ang[i])
        for k in (0,1):
            row=np.zeros(D);row[2*i+k]=-1
            rr.append(row);rhs.append(-a-PAD)
            row=row.copy();row[2*i+k]=1;row[L]=-1
            rr.append(row);rhs.append(-a-PAD)
    for k,(i,j) in enumerate(PAIRS):
        tok=arms[z[k]]['edge_codes'][k]
        u=normal(tok,ang)
        row=np.zeros(D);row[2*i:2*i+2]=-u;row[2*j:2*j+2]=u
        rr.append(row);rhs.append(-.5-half(ang[i]-ang[j])-PAD)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res=linprog(np.eye(1,D,L).ravel(),A_ub=np.asarray(rr),b_ub=np.asarray(rhs),
             bounds=[(.5,3.5)]*(D-1)+[(np.sqrt(N),4.)],method='highs',
             options=dict(time_limit=1.5,threads=1,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    assert res.success,res.message
    return np.c_[res.x[:L].reshape(N,2),ang]

def audit(q,arms,z):
    needed=[[],[]]
    for k,pair in enumerate(PAIRS):
        gap=[face_gap(q,pair,b['edge_codes'][k]) for b in arms]
        chosen=int(z[k])
        assert gap[chosen]>0
        if gap[1-chosen]<-.0001:
            needed[chosen].append(dict(pair=pair,kept=gap[chosen],other=gap[1-chosen]))
    return needed

def run(o,name,arms):
    t=time.process_time()
    r=model(arms,name=='global')
    log=dict(arm=name,status=r.message,solved=bool(r.success),nodes=r.mip_node_count,
             objective=r.fun,lower=r.mip_dual_bound,mip_gap=r.mip_gap)
    if r.x is not None:
        y=np.rint(r.x[D:F]).astype(int);z=np.rint(r.x[F:]).astype(int)
        if name=='global':assert np.ptp(z)==0
        q=exact_assignment(arms,y,z)
        bb=serialize(q);v=verify(bb,N)
        (o/(name+'.csv')).write_bytes(bb)
        ok=all(t['reason']=='ok' for t in v.values())
        worst=max(DD(t['side']) for t in v.values()) if ok else None
        log.update(orientation_bits=y.tolist(),parent_bits=z.tolist(),v20=v,legal=ok,file_sha=sha(bb),
                   worst=str(worst),necessary=audit(q,arms,z))
    log['cpu']=time.process_time()-t
    print(name,log['status'],log['nodes'],log.get('worst'),[len(c) for c in log.get('necessary',[])],log['cpu'])
    return log

def main(o):
    bb=(o/'codes.json').read_bytes()
    codes=json.loads(bb)
    assert set(codes)=={'n','parents'} and codes['n']==N
    assert all(set(t)=={'bearings','edge_codes'} and len(t['bearings'])==N and len(t['edge_codes'])==55
               for t in codes['parents'])
    result=dict(board='bbc7bca',codes_sha=sha(bb),per_arm_seconds=15,per_arm_nodes=4096)
    for arm in ('global','hybrid'):
        result[arm]=run(o,arm,codes['parents'])
        result['cpu']=time.process_time()
        (o/'result.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
