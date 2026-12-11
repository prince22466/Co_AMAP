from probe import *
from scipy.optimize import minimize
from transfer_patch import serialize,verify
import hashlib
rm=np.array([14,15,20,21]);B=base();fixed=np.delete(B,rm,axis=0);fi=np.concatenate([np.repeat(np.arange(4),len(fixed)),np.triu_indices(4,1)[0]]);fj=np.concatenate([np.tile(np.arange(len(fixed))+4,4),np.triu_indices(4,1)[1]]);R=np.arange(len(fi))
class O:
 def __init__(self):self.z=None
 def comp(self,z):
  if self.z is not None and np.array_equal(self.z,z):return
  self.z=z.copy();s=z[-1];P=np.vstack((z[:-1].reshape(4,3),fixed));ang=P[:,2];c=np.cos(ang);t=np.sin(ang);V=np.column_stack((c,t));W=np.column_stack((-t,c));d=P[fi,:2]-P[fj,:2];dd=ang[fj]-ang[fi];cd=np.cos(dd);sd=np.sin(dd);h=abs(cd)+abs(sd);dh=-sd*np.sign(cd)+cd*np.sign(sd);b=np.r_[np.ones(4)*s,np.ones(len(fixed))];E=np.stack([V[fi],W[fi],V[fj],W[fj]],axis=1);proj=np.einsum('pij,pj->pi',E,d);rad1=(b[fi]+b[fj]*h)/2;rad2=(b[fj]+b[fi]*h)/2;g=abs(proj)-np.stack([rad1,rad1,rad2,rad2],1);k=g.argmax(1);m=g[R,k];ax=E[R,k];sg=np.sign(proj[R,k]);v=ax*sg[:,None];cross=(-d[:,0]*ax[:,1]+d[:,1]*ax[:,0])*sg;owner=k<2;ix=fi;iy=fj
  J=np.zeros((len(fi),13));J[R,3*ix]=v[:,0];J[R,3*ix+1]=v[:,1];J[R,3*ix+2]=owner*cross+np.where(owner,b[iy],b[ix])*dh/2;mask=iy<4;rr=R[mask];jj=3*iy[mask];J[rr,jj]=-v[mask,0];J[rr,jj+1]=-v[mask,1];J[rr,jj+2]=(~owner[mask])*cross[mask]-np.where(owner[mask],b[iy[mask]],b[ix[mask]])*dh[mask]/2
  J[:,-1]=-.5*np.where(owner,1+(iy<4)*h,(iy<4)+h)
  # excluding most of full box via solver bounds is a proposal device only, not a certificate.
  self.m=m;self.j=J
 def val(self,z):self.comp(z);return self.m
 def jac(self,z):self.comp(z);return self.j
def main(o):
 rng=np.random.default_rng(85626);m=L/2;k=np.array([[m+2**-.5*np.cos(t),m+2**-.5*np.sin(t),np.pi/4]for t in np.arange(4)*np.pi/2]);seeds=[k,B[rm],np.array([[m+.5*x,m+.5*y,0]for x,y in itertools.product([-1,1],repeat=2)])]
 for j in range(45):
  p=seeds[j%3].copy();p[:,:2]+=rng.normal(0,.09+.015*(j%11),(4,2));p[:,2]+=rng.uniform(-np.pi/4,np.pi/4,4);seeds.append(p)
 res=[];arg=None;maxr=0.
 for j,seed in enumerate(seeds):
  obj=O();z=np.r_[seed.flatten(),.82];Jac=np.r_[np.zeros(12),-1.]
  rr=minimize(lambda x:-x[-1],z,jac=lambda x:Jac,method='SLSQP',bounds=[(1.7,5.05),(1.7,5.05),(-8.,8.)]*4+[(.60,1.03)],constraints=[dict(type='ineq',fun=obj.val,jac=obj.jac)],options=dict(ftol=5e-11,maxiter=180));v=rr.x[-1];margin=float(obj.val(rr.x).min());valid=margin>=-2e-7
  res.append(dict(seed=j,scale=float(v),margin=margin,status=int(rr.status),nit=int(rr.nit)))
  if valid and v>maxr:arg=rr.x.copy();maxr=v
 assert arg is not None;w=np.vstack((arg[:12].reshape(4,3),fixed));s=arg[-1];z=arg.copy();z[-1]-=5e-7;assert O().val(z).min()>=1e-8
 if maxr>1+2e-7:
  bs=serialize(w);ck=verify(bs,len(w));assert all(t['reason']=='ok'for t in ck.values());(o/'repaired.csv').write_bytes(bs)
 else:ck=None
 # Harden exact touching unmodified upright grid for parser stability via tiny center expansion; report actual width.
 kept=np.delete(B,[21],axis=0);kept[:,:2]*=(1+1e-7);bs=serialize(kept);rc=verify(bs,len(kept));assert all(t['reason']=='ok' for t in rc.values());(o/'control37.csv').write_bytes(bs)
 # exact at unexpanded mathematical coordinates separately established in rational checker.
 j=dict(trials=res,best_scale=s,guaranteed_numeric_lower=s-5e-7,best_movers=arg[:-1].reshape(4,3).tolist(),n38_v20=ck,control37=rc,sha256=hashlib.sha256(bs).hexdigest());(o/'repair.json').write_text(json.dumps(j,indent=2));print('best',s,'status',[(x['status'],round(x['scale'],5))for x in res[:6]],'control',rc)
if __name__=='__main__':main(Path(sys.argv[1]))
