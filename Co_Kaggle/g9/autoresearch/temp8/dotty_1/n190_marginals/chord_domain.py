"""One-axis only: integer interval-profile inventory and a continuous-center LP dual bound."""
import argparse, csv, hashlib, json, math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog,milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix
from autoresearch.temp8.dotty_1.n190_marginals.marginals import shape_data, profiles
TH=np.deg2rad(np.array([.50,6.,14.,23.,30.,36.,41.,45.]))
WIDS=(13.999999,13.992)
GRID=.085
GUARD=3e-9
def par(th):
    c,s=math.cos(th),math.sin(th)
    return (c+s)*.5,(c-s)*.5,s,1./(c*s)
def column(T,y,th,W):
    h,d,s,k=par(th)
    x=np.abs(T[:,None]-y[None,:]);r=np.abs(T[:,None]-(W-y[None,:]))
    return k*(np.clip(h-x,0,s)+np.clip(h-r,0,s))
def bank(W):
    b=[]
    e=[0.,W/2]
    for j,th in enumerate(TH):
        h,d,s,k=par(th);ys=np.unique(np.r_[h+1e-8, np.arange(h+GRID*.5,W/2,GRID),W/2])
        for z in ys:
            b.append((j,z))
            e.extend(z+u for u in (-h,-d,d,h) if 0.<z+u<W/2)
            v=W-z
            e.extend(v+u for u in (-h,-d,d,h) if 0.<v+u<W/2)
    T=np.unique(e);g=np.array([p[0]for p in b]);y=np.array([p[1]for p in b])
    A=np.empty((len(T),len(y)))
    for i,th in enumerate(TH): A[:,g==i]=column(T,y[g==i],th,W)
    return T,g,y,A
def bound(T,A,b,W,dy):
    w=np.maximum(0.,-dy)
    w[w<1e-10]=0.
    rank=np.flatnonzero(w);wv=w[rank];tv=T[rank]
    # LP rows only reserve finitely many line ordinates, but find the true
    # min dual cost of an entire pair profile over all allowable centers
    # for each chosen bearing; extrema occur at endpoints and translated
    # chord knots. Symmetrize any fractional distribution without loss.
    lower={}
    for i,th in enumerate(TH):
        h,d,s,k=par(th)
        Y=np.unique(np.r_[h,W/2,(tv[:,None]+[-h,-d,d,h]).ravel(),
                            (W-tv[:,None]+[-h,-d,d,h]).ravel()])
        Y=Y[(Y>=h)&(Y<=W/2)]
        weights=wv@column(tv,Y,th,W)
        lower[float(np.rad2deg(th))]=dict(cost=float(min(weights)),argmin=float(Y[int(np.argmin(weights))]),knots=len(Y))
    least=min(a['cost']for a in lower.values())
    safe=max(0.,least-3e-7*max(1.,wv.sum()))
    upper=2.*float(wv.sum())*b/safe
    residual=np.maximum(0.,2-w@A+GUARD)
    finite=float(w.sum()*b+8.*residual.sum())
    return dict(continuous_cost_by_degree=lower,dual_weights=np.c_[tv,wv].tolist(),
         weights_sum=float(wv.sum()),guarded_min_dual_cost=float(safe),continuous_center_upper=upper,
         finite_corrected_upper=finite,rank=len(rank))
def one(W,out,limit):
    T,g,y,A=bank(W);R=csr_matrix(np.maximum(0.,A-GUARD));rhs=W+GUARD
    lp=linprog(-2.*np.ones(len(y)),A_ub=R,b_ub=np.full(len(T),rhs),
          options={'threads':1},bounds=[(0,8.)]*len(y),method='highs')
    assert lp.success
    b=bound(T,R.toarray(),rhs,W,lp.ineqlin.marginals)
    token=str(W).replace('.','_')
    d=dict(W=W,pair_inventory=len(y),knots=len(T),lbguard=GUARD,degree_bank=np.rad2deg(TH).tolist(),
           lp_count=-float(lp.fun),bounds=b,MIP=None)
    (out/f'w{token}_bound.json').write_text(json.dumps(d,indent=2)+'\n')
    print(W,'LP',d['lp_count'], 'continuous center relaxed upper',b['continuous_center_upper'],flush=True)
    if d['lp_count']<190-1e-5 or limit<=0.:return d
    M=milp(-2.*np.ones(len(y)),constraints=LinearConstraint(csr_matrix(A),-np.inf,W-1e-6),
               integrality=np.ones(len(y)),bounds=Bounds(0.,8.),options={'threads':1,'time_limit':limit,'mip_rel_gap':0.})
    hit=None
    if M.x is not None:
        w=np.rint(M.x).astype(int);assert max(abs(M.x-w))<1e-4
        Y=np.repeat(y,w);th=np.repeat(TH[g],w)
        cc=np.r_[Y,W-Y];tt=np.r_[th,th]
        exact=float(profiles(cc,shape_data(tt))[0].max())
        path=out/f'w{token}_chart.tsv'
        with path.open('w')as f:
            f.write('center_axis\tbearing_rad\n')
            for x,a in zip(cc,tt,strict=True): f.write(f'{x:.17g}\t{a:.17g}\n')
        hit=dict(units=len(cc),worst_line_width=exact,legal_in_1d=exact<=W,integer_pairs_by_bearing={str(z):int(np.count_nonzero(th==z))for z in TH},
                 folded_credit=float(np.sum((np.cos(tt)+np.sin(tt)-1)/(np.cos(tt)+np.sin(tt)+1))),
                 chart=path.name,chart_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    d['MIP']=dict(status=int(M.status),message=M.message,objective=None if M.fun is None else -float(M.fun),
                  dual_upper=None if not hasattr(M,'mip_dual_bound') or M.mip_dual_bound is None else -float(M.mip_dual_bound),
                  nodes=None if not hasattr(M,'mip_node_count') or M.mip_node_count is None else int(M.mip_node_count),limit=limit,incumbent=hit)
    (out/f'w{token}_bound.json').write_text(json.dumps(d,indent=2)+'\n')
    print(W,d['MIP'],flush=True)
    return d
def audit(out):
    data=json.loads((out/'receipt.json').read_text())
    checked=[]
    for d in data['runs']:
        L=d['W'];t,g,yy,A=bank(L)
        # Re-evaluate the stored dual from its actual support, without HiGHS.
        dw=np.array(d['bounds']['dual_weights']);ix=np.searchsorted(t,dw[:,0]);assert np.array_equal(t[ix],dw[:,0])
        ww=np.zeros(len(t));ww[ix]=dw[:,1]
        assert np.all(ww>=0.)
        archived=bound(t,np.maximum(0.,A-GUARD),L+GUARD,L,-ww)
        assert abs(archived['finite_corrected_upper']-d['bounds']['finite_corrected_upper'])<1e-10
        assert abs(archived['continuous_center_upper']-d['bounds']['continuous_center_upper'])<1e-10
        R=d.get('MIP',None);inc=None if R is None else R.get('incumbent')
        item=dict(W=L,finite_corrected_upper=archived['finite_corrected_upper'])
        if inc:
            path=out/inc['chart'];assert hashlib.sha256(path.read_bytes()).hexdigest()==inc['chart_sha256']
            xy=np.loadtxt(path,skiprows=1)
            assert len(xy)==inc['units']
            h=shape_data(xy[:,1])[0]
            assert min(xy[:,0]-h)>=-1e-12 and max(xy[:,0]+h)<=L+1e-12
            M=float(max(profiles(xy[:,0],shape_data(xy[:,1]))[0]))
            assert abs(M-inc['worst_line_width'])<1e-11
            item.update(incumbent_count=len(xy),verified_chord_max=M)
        checked.append(item)
    return dict(audit='stored dual and selected poses replayed without an optimizer, one axis only',runs=checked)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);a.add_argument('--time-limit',type=float,default=25.);a.add_argument('--audit',action='store_true');z=a.parse_args()
    if z.audit:
        print(json.dumps(audit(z.out),indent=2));return
    z.out.mkdir(exist_ok=True,parents=True)
    out=[one(W,z.out,z.time_limit)for W in WIDS]
    (z.out/'receipt.json').write_text(json.dumps(dict(widths=WIDS,angular_scope='listed only; no donor or target poses',
                  symmetric_wlog_fractional_dual=True,model='1-D only; no 2-D legalization or score',runs=out),indent=2)+'\n')
if __name__=='__main__':main()
