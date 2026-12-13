"""A small permutation-equivariant set denoiser; no test archive is opened to fit weights."""
from data import *
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import warnings,time
from sklearn.exceptions import ConvergenceWarning
def sat(q,H):
 p=q[:,:2];a=q[:,2];n=len(q);i,j=np.triu_indices(n,1);A=np.stack([a[i],a[i]+P/2,a[j],a[j]+P/2],axis=1);u=np.stack([np.cos(A),np.sin(A)],axis=2);v=p[i]-p[j];d=(v[:,None,:]*u).sum(2);h=(1+np.abs(np.cos(a[i]-a[j]))+np.abs(np.sin(a[i]-a[j])))*.5;K=np.abs(d).argmax(1);m=np.arange(len(i));N=u[m,K]*np.sign(d[m,K,None]);e=np.maximum(h-abs(d[m,K]),0);wall=np.maximum(abs(p)+half(a[:,None])-H/2,0);return i,j,e,N,wall
def proj(q,H,reps=3):
 w=q.copy()
 for _ in range(reps):
  i,j,e,N,wall=sat(w,H);delta=np.zeros((len(q),2));num=np.zeros(len(q));g=(e[:,None]*N)*.5
  np.add.at(delta,i,g);np.add.at(delta,j,-g);np.add.at(num,i,e>0);np.add.at(num,j,e>0);w[:,:2]+=.82*delta/(np.maximum(1,num)**.5)[:,None]-.83*np.sign(w[:,:2])*wall
 return w
def features(q,H):
 p=q[:,:2];a=q[:,2];n=len(q);ia=np.arange(n);D=p[None,:,:]-p[:,None,:];r=np.linalg.norm(D,axis=2);np.fill_diagonal(r,1e3);c=np.cos(4*a);s=np.sin(4*a);ls=[p/H,c[:,None],s[:,None],np.clip(H/2-np.c_[p,-p],0,2.4),np.repeat([[np.mean(c),np.mean(s),np.std(c),np.std(s)]],n,axis=0)]
 G=np.lexsort((D[:,:,1],D[:,:,0],r),axis=1)
 for z in range(6):
  if z>=n-1:ls.append(np.zeros((n,7)));continue
  j=G[:,z];d=D[ia,j];R=r[ia,j];ls.append(np.c_[d,R-1,c[j],s[j],np.cos(4*(a[j]-a)),np.sin(4*(a[j]-a))])
 # Symmetric sum across ALL other tiles at two length scales, with an angularly resolved
 # first and second moment. Includes distant global placement context, no fixed IDs or patch.
 for scale in [1.35,2.8]:
  K=np.exp(-(r/scale)**2);tot=K.sum(1);w=K/(tot[:,None]+1e-10);u=D/(r[:,:,None]+1e-12);ls.append(np.c_[tot,(w[:,:,None]*D).sum(1),w@c,w@s,(w*u[:,:,0]*u[:,:,1]).sum(1),(w*(u[:,:,0]**2-u[:,:,1]**2)).sum(1),(w*(np.cos(4*(a[None,:]-a[:,None])))).sum(1)])
 # Geometry-only local projection feature accessible to BOTH learned arms.
 j=proj(q,H,1)[:,:2]-p;ls.append(j/.085)
 return np.column_stack(ls)
def augment(q,r,shuffle=False):
 p,H=align(q);q=iso(p,int(r.integers(8)));q=q[r.permutation(len(q))];perm=r.permutation(len(q))
 if shuffle:q[:,2]=q[perm,2]
 x=q.copy();x[:,:2]+=r.normal(0,.085,(len(q),2));x[:,2]+=r.normal(0,.1,len(q));return x,q,H
def trained(o,mode):
 inp=np.load(o/'training_only.npz');keys=sorted(inp);rr=np.random.default_rng(4110);ids=rr.permutation(len(keys));hold={keys[z] for z in ids[:3]};train=[k for k in keys if k not in hold];assert len(train)>=4
 X=[];Y=[];rng=np.random.default_rng(41006)
 for _ in range(80):
  for k in train:
   z,q,H=augment(inp[k],rng,mode==1);ind=rng.choice(len(q),24,replace=len(q)<24);F=features(z,H);y=q-z;y[:,:2]/=.085;y[:,2]/=.10;X.append(F[ind]);Y.append(y[ind])
 X=np.vstack(X);Y=np.vstack(Y);ss=StandardScaler().fit(X);M=MLPRegressor(hidden_layer_sizes=(32,),activation='tanh',solver='adam',alpha=1.5,batch_size=384,learning_rate_init=.002,max_iter=42,tol=0.,n_iter_no_change=100,random_state=29052)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',ConvergenceWarning);M.fit(ss.transform(X),Y)
 F=features(inp[train[0]],align(inp[train[0]])[1]);perm=rng.permutation(len(F));inv=np.argsort(perm);fp=features(inp[train[0]][perm],align(inp[train[0]])[1])[inv];# exact rank ties in perfect grids can reorder neighbors; no claims at equidistant order ties unless tie-breaking made coordinate deterministic.
 J=dict(train=train,heldout_lower=sorted(hold),supervised_tile_draws=len(Y),augmented_layouts=80*len(train),learned_parameters=int(sum(w.size for w in M.coefs_+M.intercepts_)),features=X.shape[1],mode='joint' if mode==0 else 'per-example random reassignment of clean bearings before shared corruption')
 (o/f'model_{mode}.json').write_text(json.dumps(J,indent=2));np.savez(o/f'weights_{mode}.npz',mean=ss.mean_,scale=ss.scale_,a=M.coefs_[0],b=M.intercepts_[0],c=M.coefs_[1],d=M.intercepts_[1]);print(J)
def predict(w,x,H):
 F=features(x,H);v=np.tanh(((F-w['mean'])/w['scale'])@w['a']+w['b'])@w['c']+w['d'];return x+np.clip(v,-2.5,2.5)*[.085,.085,.10]
if __name__=='__main__':trained(Path(sys.argv[1]),int(sys.argv[2]))
