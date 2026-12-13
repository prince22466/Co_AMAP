from field import *
import sys,time,json
# The final score/rounding always uses the true unit-square clash matrix.
class Press(Field):
 def __init__(self,L,nxy=12,ang=8):
  super().__init__(L,nxy,ang);p=self.P;ids=np.arange(p);ds=np.where(ids<=p//2,ids,ids-p)*self.h;dx,dy=np.meshgrid(ds,ds,indexing='ij')
  self.by={}
  for scale in [.64,.78,.9,1.]:
   B=[];K=[];aa=self.a
   for a in aa:
    co,si=np.cos(a),np.sin(a);stamp=np.zeros_like(dx)
    for sx,sy in [(i,j)for i in [-.375,-.125,.125,.375]for j in [-.375,-.125,.125,.375]]:
     u=dx+sx*self.h;v=dy+sy*self.h;stamp+=np.maximum(abs(u*co+v*si),abs(v*co-u*si))<=scale*.5
    B.append(stamp/16)
    row=[]
    for b in aa:
     c,s=np.cos(b),np.sin(b);over=np.maximum.reduce([abs(dx*co+dy*si),abs(dy*co-dx*si),abs(dx*c+dy*s),abs(dy*c-dx*s)])<scale*.5*(1+abs(co*c+si*s)+abs(si*c-co*s))+3e-6;row.append(over)
    K.append(row)
   B=np.array(B,np.float32);self.by[scale]=(fft.rfft2(np.array(K,np.float32),workers=1),fft.rfft2(B,workers=1),B.sum(axis=(1,2)).mean())
 def anneal(self,n,seed,method,it=250,snapshots=None):
  rng=np.random.default_rng(seed);v=(np.exp(rng.normal(size=self.allowed.shape)) *self.allowed).astype(np.float32);v/=v.sum();dual=np.zeros((self.P,self.P),np.float32);log=[]
  for t in range(it):
   if method in ('grow','both'):scale=.64 if t<.24*it else .78 if t<.42*it else .9 if t<.60*it else 1.
   else:scale=1.
   K,B,nom=self.by[scale];ft=fft.rfft2(v,s=(self.P,self.P),workers=1);mu=fft.irfft2(np.einsum('ijxy,jxy->ixy',K,ft,optimize=False),s=(self.P,self.P),workers=1)[:,:self.m,:self.m];f=float(np.sum(v*mu))
   e=mu/f;occ=n*fft.irfft2((B*ft).sum(0),s=(self.P,self.P),workers=1);ex=np.maximum(occ-1,0);temp=.10*max(0.,1-t/(.65*it))**1.5
   if method in ('press','both'):
    dual=np.maximum(0.,np.minimum(4,dual*.995+.04*(occ-1.0)))
    pix=2*ex+dual;gm=fft.irfft2(B.conjugate()*fft.rfft2(pix,workers=1),s=(self.P,self.P),workers=1)[:,:self.m,:self.m]/nom;e+=gm
   e+=temp*np.log(np.maximum(v,1e-25));e-=float(np.sum(v*e));step=.8 if method in ('press','both')else 1.6
   v*=np.exp(np.clip(-step*e,-10,10));v+=self.allowed*(2e-11 if t<it*.8 else 1e-20);v/=v.sum()
   if snapshots is not None and (t+1) in (60,105,150,250):snapshots[t+1]=v.copy()
   if t%25==0:log.append([t,scale,1/f,float(occ.max())])
  return v,log
def run():
 for n,L in [(11,3.98),(17,4.95)]:
  o=Press(L,12,8);bb={};res=[]
  for seed in range(3):
   for meth in ['cold','grow','press','both']:
    v,l=o.anneal(n,seed+742,meth);w,ds=decode(o,v,seed,cap=1600,nt=3);ds['full_inverse']=1/float((v*o.mu(v)).sum());res.append((seed,meth,ds,l))
    if len(w)>bb.get(meth,0):bb[meth]=len(w);np.savetxt(f'p{n}_{meth}.csv',w,delimiter=',',header='x,y,angle',comments='',fmt='%.17g')
   print('n',n,'seed',seed,bb,flush=True)
  open(f'p{n}.json','w').write(json.dumps(res,indent=2))
if __name__=='__main__':run()
