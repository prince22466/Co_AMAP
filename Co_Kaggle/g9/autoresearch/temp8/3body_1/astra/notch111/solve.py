from experiment import *
def clique(q,seconds):
 n=len(q)
 if not n:return [],True,0
 if n>3200:raise ValueError(f'{n} candidates exceeds declared per component budget')
 conf=np.zeros((n,n),bool)
 for i in range(0,n,80):conf[i:i+80]=matrix(q[i:i+80],q)<=2e-7
 P=(1<<n)-1;nb=[int.from_bytes(np.packbits(~r,bitorder='little').tobytes(),'little') for r in conf]
 best=[];start=time.monotonic();nodes=0
 # multiple legal greedy bounds, including axis-first to enforce no density drop from held-out directions.
 for key in [np.lexsort((q[:,0],q[:,1],abs(q[:,2]))),np.lexsort((q[:,1],q[:,0],abs(q[:,2]))),np.argsort(conf.sum(1))]:
  ids=[];mask=P
  for i0 in key:
   i=int(i0)
   if mask>>i&1:ids.append(i);mask&=nb[i]
  if len(ids)>len(best):best=ids
 def visit(mask,path):
  nonlocal nodes,best
  nodes+=1
  if len(path)>len(best):best=path.copy()
  if nodes%30==0 and time.monotonic()-start>seconds:raise TimeoutError
  rem=mask;vs=[];bs=[];k=0
  while rem:
   k+=1;avail=rem
   while avail:
    v=avail&(-avail);i=v.bit_length()-1;vs.append(i);bs.append(k);rem^=v;avail&=~(v|nb[i])
  for i,b in zip(vs[::-1],bs[::-1]):
   if b+len(path)<=len(best):return
   visit(mask&nb[i],path+[i]);mask&=~(1<<i)
 try:visit(P,[]);done=True
 except TimeoutError:done=False
 return best,done,nodes
def candidates(b,L0,parts):
 pts=np.concatenate(parts);ii=np.repeat(np.arange(len(parts)),list(map(len,parts)));tree=cKDTree(pts/S)
 Q=[[] for p in parts]; modes=[0.,math.pi/4,math.atan(1/3),-math.atan(1/3)]
 for t in modes:
  hw=(abs(math.cos(t))+abs(math.sin(t)))/2+1e-6
  aa=b[b[:,2]==0]
  def events(ax):
   w=np.r_[np.arange(hw,L0-hw+1e-10,.125),L0/2+(np.arange(-6,7)+.5)*P,L0/2+np.arange(-6,7)*P,hw+np.arange(12)*P,L0-hw-np.arange(12)*P,aa[:,ax]+.5+hw+1e-6,aa[:,ax]-.5-hw-1e-6]
   return np.unique(np.round(w[(w>=hw-1e-9)&(w<=L0-hw+1e-9)],10))
  xx,yy=events(0),events(1);x,y=np.meshgrid(xx,yy);q=np.c_[x.ravel(),y.ravel(),np.full(x.size,t)]
  # Include both removed tip poses: the reassembly cannot be worse merely because an old tile center is missing.
  d=7 if L0>7 else 3
  if t==math.pi/4:q=np.vstack([q,[[L0/2+z*(d-1)*P/math.sqrt(2),L0/2,t] for z in [-1,1]]])
  dst,ix=tree.query(q[:,:2]);q=q[dst<.009];ix=ix[dst<.009]
  for k in range(len(parts)):
   zk=q[ii[ix]==k];acc=[]
   for j in range(0,len(zk),80):
    z=zk[j:j+80];acc.extend(z[matrix(z,b).min(1)>2e-7])
   Q[k].extend(acc)
 return [np.array(q).reshape(-1,3) for q in Q]
def run(mode):
 b,d,L0=make(mode);c=checks(b); assert all(v['reason']=='ok' for v in c.values())
 parts=outer(b,L0);qs=candidates(b,L0,parts);ret=[];add=[]
 for i,q in enumerate(qs):
  cl,done,nodes=clique(q,4.0);ret.append(dict(ncomponent=i,sites=len(q),n=len(cl),optimal_finite=done,nodes=nodes)); 
  if cl:add.extend(q[cl])
  print(mode,ret[-1],flush=True)
 a=np.array(add).reshape(-1,3);bb=np.vstack([b,a]);cr=checks(bb)
 # Component max witnesses verified together. If conflicts exist do not claim independent sum.
 assert all(v['reason']=='ok' and float(v['side'])<L0+1e-7 for v in cr.values()), cr
 rec=dict(shape=d,base=len(b),L=L0,n=len(bb),extra=len(a),phis=[(float(t),int((a[:,2]==t).sum())) for t in np.unique(a[:,2])],components=ret,checks=cr)
 np.savetxt(f'{mode}.csv',bb,header='x,y,angle',comments='',delimiter=',',fmt='%.16g');pathlib.Path(f'run_{mode}.json').write_text(json.dumps(rec,indent=2)+'\n');print(mode,'=>',len(bb),flush=True)
if __name__=='__main__':run(sys.argv[1])
