from experiment import *
def strips(p,rot):
 # Optimize horizontal/diagonal strip cuts. Rect angular bounds computed with integers.
 den=2 if rot else 1
 z=np.stack([p.sum(1),p[:,0]-p[:,1]],1) if rot else p
 d=H if rot else H//2;key,ik=np.unique(z[:,1],return_inverse=True)
 f=np.full(len(key)+1,999,int);f[0]=0;back={};mn=np.full(len(key),2**50,dtype=np.int64);mx=-mn.copy();np.minimum.at(mn,ik,z[:,0]);np.maximum.at(mx,ik,z[:,0]);mn-=d;mx+=d
 for j in range(len(key)):
  lo=mn[j];hi=mx[j]
  for i in range(j,-1,-1):
   ht=int(key[j]-key[i]+2*d)
   if ht**2>=den*S*S:break
   lo=min(lo,mn[i]);hi=max(hi,mx[i]); w=math.isqrt(den*S*S-1-ht*ht); k=max(1,(int(hi-lo)+w-1)//w)
   if f[i]+k<f[j+1]:f[j+1]=f[i]+k;back[j+1]=[i,int(k),int(lo),int(hi),int(key[i]-d),int(key[j]+d)]
 j=len(key);out=[]
 while j: t=back[j];out.append(t);j=t[0]
 return dict(cap=int(f[-1]),rot=rot,segments=out)
def run(mode):
 b,d,L0=make(mode);pts=outer(b,L0);v=[]
 for p in pts:
  o=[]
  for sw in (False,True):
   for rot in (False,True):
    a=strips(p[:,::-1] if sw else p,rot);a['sw']=sw;o.append(a)
  v.append(min(o,key=lambda a:a['cap']))
 rec=dict(mode=mode,base=len(b),per_lobe=v,upper=len(b)+sum(r['cap'] for r in v));print(mode,list(r['cap'] for r in v),rec['upper'],flush=True);pathlib.Path('strip_'+mode+'.json').write_text(json.dumps(rec,indent=2)+'\n')
if __name__=='__main__':
 for m in sys.argv[1:]:run(m)
