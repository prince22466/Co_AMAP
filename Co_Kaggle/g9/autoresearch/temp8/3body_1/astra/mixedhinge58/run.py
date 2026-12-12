"""One fixed seed, paired hard mixed-integer line-release and exact replay; no external poses."""
from base import *
from scipy.optimize import milp,Bounds,LinearConstraint
import warnings
warnings.filterwarnings('ignore',message='Unrecognized options detected:')
Q=7.98/8+.0001 # A common line with 8 chords >=Q precludes even L=7.98.
def radii(a):
 c=np.cos(abs(a));s=np.sin(abs(a));return .5*(c+s)-Q*c*s
def gate():
 seed=json.load(open('seed.json'));t=seed['pieces'];k,f,w=param(t);p,g,a,_,_=geom(k,f,w)
 cells=np.rint(p-.5).astype(int);C=set(map(tuple,cells));vac=sorted(set(itertools.product(range(8),repeat=2))-C)
 assert len(C)==58 and len(vac)==6 and len(set(x for x,y in vac))==len(set(y for x,y in vac))==6
 assert [sum(k==j) for j in [4,5,2]]==[7,7,1]
 bmp=sum(1<<(y*8+x) for x,y in vac);assert bmp==int(seed['holes_bitmap'],16)
 groups=lines(k,f,w);assert len(groups)==4
 return k,f,w,groups,dict(holes=vac,full_lines=[['xy'[d],key] for d,key,ii in groups],piece_counts=[7,7,1],nodes=seed['nodes'])
def line_info(p,a,groups):
 R=radii(a);v={}
 for d,key,ii in groups:
  v['xy'[d]+str(key)]=dict(span=float(np.ptp(p[ii,d])),intersection=float((p[ii,d]+R[ii]).min()-(p[ii,d]-R[ii]).max()))
 return v
def global_info(p,a):
 R=radii(a);out={}
 for d in (0,1):
  lo=p[:,d]-R;hi=p[:,d]+R;end=np.unique(np.r_[lo,hi]);mid=(end[1:]+end[:-1])/2
  mask=((lo[None,:]<mid[:,None])&(hi[None,:]>mid[:,None]));cnt=mask.sum(1);j=int(np.argmax(cnt));out['xy'[d]]=dict(maximum_depth=int(cnt[j]),interval=[float(end[j]),float(end[j+1])],members=np.flatnonzero(mask[j]).tolist(),measure_ge8=float(np.diff(end)[cnt>=8].sum()))
 return out
def hardlift(k,f,w,gr,force,frame='rigid',span=1.65,sec=8):
 p,g,a,_,_=geom(k,f,w);n=len(g);R=radii(a);ii,jj=np.triu_indices(n,1)
 if frame=='released':g=np.arange(n);anchor=p
 else:anchor=w[:,:2]
 m=len(anchor);off=p-anchor[g];u0=2*m;lb=list((anchor-span).ravel())+[0.];ub=list((anchor+span).ravel())+[10.4];cost=[0.]*(2*m)+[1.];integ=[0]*len(lb);I=[];J=[];V=[];L=[];H=[]
 def add(js,vs,l,h):
  I.extend([len(L)]*len(js));J.extend(js);V.extend(vs);L.append(l);H.append(h)
 def var(l,h,integer=0):
  j=len(lb);lb.append(l);ub.append(h);cost.append(0.);integ.append(integer);return j
 for i in range(n):
  ha=h(a[i])+PAD
  for d in (0,1):add([2*g[i]+d],[1.],ha-off[i,d],np.inf);add([2*g[i]+d,u0],[1.,-1.],-np.inf,-ha-off[i,d])
 mask=g[ii]!=g[jj];ii,jj=ii[mask],jj[mask];_,axes,_,_=overlaps(p,a,ii,jj)
 for i,j,u in zip(ii,jj,axes):
  # All interpiece pairs, not just close pairs. Separating faces are chosen before this fit.
  delta=off[j]-off[i];add([2*g[i],2*g[i]+1,2*g[j],2*g[j]+1],list(np.r_[u,-u]),-np.inf,u@delta-.5-h(a[i]-a[j])-PAD)
 if force:
  for d,key,ids in gr:
   z=var(-2.,12.);low=[];high=[]
   for i in ids:
    yl=var(0.,1.,1);yh=var(0.,1.,1);low.append(yl);high.append(yh);v=2*g[i]+d
    # low end witness: center_i+R_i+guard < z.
    # high end witness: center_j-R_j-guard > z.
    M=32.;add([v,z,yl],[1,-1,M],-np.inf,M-R[i]-off[i,d]-.004);add([v,z,yh],[-1,1,M],-np.inf,M-R[i]+off[i,d]-.004)
   add(low,np.ones(len(low)),1,1);add(high,np.ones(len(high)),1,1)
 A=sparse.coo_matrix((V,(I,J)),shape=(len(L),len(lb))).tocsc()
 r=milp(cost,integrality=integ,bounds=Bounds(lb,ub),constraints=LinearConstraint(A,L,H),options={'threads':1,'time_limit':sec,'mip_rel_gap':.0005,'mip_feasibility_tolerance':1e-8,'primal_feasibility_tolerance':1e-8,'random_seed':4})
 z=dict(status=r.message,time_budget_s=sec,primal=r.fun,dual_bound=getattr(r,'mip_dual_bound',None))
 if r.x is None:return z,None
 xy=r.x[:2*m].reshape(m,2);v=np.c_[xy[g]+off,a];v20=checks(v);z.update(v20=v20,old_lines=line_info(v[:,:2],a,gr),global_lines=global_info(v[:,:2],a),angles_at_least3=int(sum(abs(a)>=np.deg2rad(3)-1e-9)))
 if force and any(h['intersection']>-.007999 for h in z['old_lines'].values()):raise ValueError(z)
 if not all(t['reason']=='ok' for t in v20.values()):return z,None
 return z,v
def main():
 k,f,w0,gr,check=gate();print('gate',check,flush=True)
 # Moderately rotated pairs before any continuous refit; balanced countertilts reflect local headings.
 # The constrained fit itself chooses the physical low/high endpoints and enforces a strict gap at each full line.
 rot=np.deg2rad(11);w=w0.copy();w[:,2]+=f*rot;w[k!=2,3]=-2*rot;w[k==2,2]=w0[k==2,2]
 result={'gate':check,'q':Q,'initial':line_info(geom(k,f,w)[0],geom(k,f,w)[2],gr),'arms':{}}
 for frame in ['rigid','released']:
  for force in [False,True]:
   name=frame+('Release' if force else 'NoRelease')
   z,v=hardlift(k,f,w,gr,force,frame)
   if v is not None:np.savetxt(name+'.csv',v,delimiter=',',fmt='%.16g')
   print(name,z['status'],z['primal'],{d:e['maximum_depth'] for d,e in z.get('global_lines',{}).items()},flush=True)
   result['arms'][name]=z
   Path('receipt.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
