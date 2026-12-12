"""Enumerate every 4x4 vacancy topology with no full row/column modulo D4.
Transfer S5's tile identities and orientations by unlabelled assignment;
the reference layout is never loaded."""
from free_normals import *
from scipy.optimize import linear_sum_assignment
from itertools import combinations
def grid_masks():
    masks={}
    for empty in combinations(range(16),5):
        a=np.ones(16,np.uint8);a[list(empty)]=0;a=a.reshape(4,4)
        if max(a.sum(0).max(),a.sum(1).max())>3:continue
        views=[np.rot90(z,k) for k in range(4) for z in (a,a.T)]
        key=min(z.tobytes() for z in views)
        if key not in masks:masks[key]=np.frombuffer(key,dtype=np.uint8).reshape(4,4)
    return [masks[key] for key in sorted(masks)]
def jobs():
    s=readold();s[:,:2]-=1.94341433
    for m,mask in enumerate(grid_masks()):
        a0=(np.argwhere(mask>0)-1.5)*.98
        for k in range(4):
            a=a0.copy()
            for _ in range(k):a=a@PERP
            ii,jj=linear_sum_assignment(((s[:,None,:2]-a[None,:,:])**2).sum(2))
            target=a[jj];r=.87
            q=s.copy();q[:,:2]=(1-r)*s[:,:2]+r*target+2.
            yield f'mask{m:02d}-turn{k}',q
def fit(job):
    tag,p=job;r,L,status,slack,it=opt(p,maxit=85)
    if slack>=-2e-8:
        # second trust region recenters the solve for coherent long-distance moves
        r2,L2,s2,sl2,it2=opt(r,maxit=70)
        if sl2>=-2e-8 and L2<=L:r,L,status,slack,it=r2,L2,s2,sl2,it+it2
        check=multiroute(r)
    else:check={}
    return dict(tag=tag,L=L,status=status,slack=slack,it=it,
                v20=check,cert=max(float(x['side']) for x in check.values()) if check and all(x['side'] is not None for x in check.values()) else None),r
def main():
    d={'gate_for_reporting_only':3.878058098250354,'template_orbits':len(grid_masks()),'full_rows_or_cols':False,'S5_only_sha256':hashlib.sha256((HERE/'input_s5_n11.csv').read_bytes()).hexdigest(),'runs':[]};best=99.
    with ProcessPoolExecutor(2,mp_context=__import__('multiprocessing').get_context('spawn')) as pool:
        for record,p in pool.map(fit,jobs()):
            d['runs'].append(record);score=record['cert']
            if score is not None and score<best:
                best=score;d['winner']=record['tag']
                save_candidates(HERE/'masks_winner11.csv',{11:[[format(v,'.17g') for v in row] for row in p]})
                print('new',record['tag'],score,flush=True)
            if len(d['runs'])%10==0:save(d,'masks_receipt')
    save(d,'masks_receipt')
if __name__=='__main__':main()
