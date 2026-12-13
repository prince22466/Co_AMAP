"""Last blind starts: donor labels are redistributed into opposing staircase banks."""
from continue29 import *
def gen(src,out):
    orig=align(read28(src)[0]);orig[:,:2]-=length(orig)/2;orig=np.r_[orig,[[0,0,np.pi/4]]]
    L=5.94;rg=np.random.default_rng(69232);ans=[]
    for profile in [(4,3,2,1),(4,3,2,1,1),(5,3,2,1),(4,4,2,1),(4,3,2,2),(4,3,3,1),(4,3,1,1),(5,4,2,1)]:
        bank=np.array([[.5+x-L/2,.5+y-L/2] for y,k in enumerate(profile) for x in range(k)])
        for skew in [False,True]:
            bank2=-bank.copy()
            if skew:bank2=bank2[:,::-1].copy()
            axis=np.r_[bank,bank2];need=29-len(axis)
            if need<1:continue
            for ang in [17,27,36,45,-17,-27,-36]:
                ar=np.deg2rad(ang);rot=np.array([[np.cos(ar),np.sin(ar)],[-np.sin(ar),np.cos(ar)]])
                lattice=np.array([[x,y] for x in range(-5,6) for y in range(-5,6)])@rot
                radius=.5+half(ar);best=None
                for shift in rg.uniform(-.5,.5,(12,2)):
                    sites=lattice+shift@rot; sites=sites[np.max(abs(sites),axis=1)<L/2-.28]
                    d=sites[:,None,:]-axis
                    overlap=np.maximum(0,radius-np.maximum(np.abs(d).max(2),np.abs(d@rot.T).max(2)))
                    wall=np.maximum(0,abs(sites).max(1)+half(ar)-L/2)
                    pen=(overlap**2).sum(1)+wall**2
                    pick=np.argsort(pen)[:need];z=pen[pick].sum()
                    if best is None or z<best[0]:best=(z,sites[pick])
                lay=np.r_[np.c_[axis,np.zeros(len(axis))],np.c_[best[1],np.full(need,ar)]]
                i,j=linear_sum_assignment(cdist(orig[:,:2],lay[:,:2]));lay=lay[j]
                blend=.90; p=orig.copy();p[:,:2]=(1-blend)*orig[:,:2]+blend*lay[:,:2]
                p[:,2]+=(np.mod(lay[:,2]-p[:,2]+np.pi/4,np.pi/2)-np.pi/4)*blend
                p+=rg.normal(0,.01,p.shape);ans.append(p)
    return np.array(ans)
def main(src,out,mode):
    if mode=='prepare':
        a=gen(src,out);np.save(out/'stair_seed.npy',a)
        (out/'stairs_registration.json').write_text(json.dumps({'sha256':hashlib.sha256(a.astype('<f8').tobytes()).hexdigest(),'count':len(a),'stages':[5.95,5.92,5.94044],'maxfun':[140,410,350],'blend_from_donor_28pluscenter':.9,'no_target_access':True}));return
    mode=int(mode);S=np.load(out/'stair_seed.npy');reg=json.loads((out/'stairs_registration.json').read_text());best=None;rr=[]
    for j,q in enumerate(S):
        q=q.copy();st=[]
        for L,num in zip(reg['stages'],reg['maxfun']):
            def obj(x):
                f,g,s=ev(x.reshape(-1,3),L,mode);return f,g.ravel()
            z=minimize(obj,q.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=num,maxfun=num,ftol=1e-16,gtol=1e-9,maxls=24));q=z.x.reshape(-1,3)
            tmp=align(q);tmp[:,:2]+=1e-6;r=refit(tmp,6.6,.6,clearance=8e-8);st.append([z.nfev,None if r is None else r[0]])
            if r is not None and (best is None or r[0]<float(best[0])+4e-7):
                bb=serialize(r[1]);v=verify(bb,29)
                if all(t['reason']=='ok' for t in v.values()):
                    side=max(DD(t['side']) for t in v.values())
                    if best is None or side<best[0]:
                        best=(side,j,v,hashlib.sha256(bb).hexdigest());(out/f'stair_best_{mode}.csv').write_bytes(bb)
        rr.append(st)
    (out/f'stair_{mode}.json').write_text(json.dumps(dict(rows=rr,best=[str(best[0]),*best[1:]],passed=best[0]<=DD(str(GATE)))))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
