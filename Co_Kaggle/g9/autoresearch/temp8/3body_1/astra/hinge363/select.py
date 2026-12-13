import sys,numpy as np,math,time,json
from pathlib import Path
name=sys.argv[1];f=np.loadtxt(name+'_fixed.txt',ndmin=2);p=np.unique(np.loadtxt(name+'_pool.txt',ndmin=2),axis=0);n=len(p);D=p[:,:2];c=np.cos(p[:,2]);s=np.sin(p[:,2]);adj=[]
for i in range(n):
 x,y=(D-D[i]).T;r=.5*(1+abs(c[i]*c+s[i]*s)+abs(c[i]*s-s[i]*c));m=np.maximum.reduce([abs(c[i]*x+s[i]*y),abs(c[i]*y-s[i]*x),abs(c*x+s*y),abs(c*y-s*x)])-r;adj.append(int.from_bytes(np.packbits(m>1e-7,bitorder='little').tobytes(),'little'))
def color(P):
 o=[];b=[];k=0
 while P:
  k+=1;avail=P
  while avail:
   t=avail&-avail;j=t.bit_length()-1;P^=t;avail^=t;avail&=~adj[j];o.append(j);b.append(k)
 return o,b

def solve(P,best):
 timed=False;nodes=0;started=time.monotonic();
 def rec(C,P):
  nonlocal nodes,best,timed
  nodes+=1
  if nodes%64==0 and time.monotonic()-started>1.:timed=True;return
  o,b=color(P)
  for k in reversed(range(len(o))):
   if timed or len(C)+b[k]<=len(best):return
   i=o[k];Q=P&adj[i]
   if Q:rec(C+[i],Q)
   elif len(C)+1>len(best):best=C+[i]
   P^=1<<i
 initial=color(P)[1][-1] if P else 0;rec([],P);return best,timed,initial if timed else len(best)
angs=np.unique(p[:,2]);single=[];sdata=[]
for a in angs:
 bits=int.from_bytes(np.packbits(p[:,2]==a,bitorder='little').tobytes(),'little');b,t,upper=solve(bits,[]);sdata.append((float(a),len(b),upper));
 if len(b)>len(single):single=b
mix,t,upper=solve((1<<n)-1,single);out={'name':name,'pool':n,'bank':len(f),'single':sdata,'best_single':len(single),'best_mixed':len(mix),'mixed_bound':upper,'mixed_transition_angles':list(map(float,p[mix,2]))};
for what,idx in [('mixed',mix),('single',single)]:np.savetxt(name+'_'+what+'.csv',np.r_[f,p[idx]],delimiter=',',header='x,y,angle',comments='',fmt='%.17g')
# Require opposite signs successively along a tangent-like coordinate (y−0.2x).
ord0=np.argsort(p[:,1]-.2*p[:,0],kind='stable');sign=np.sign(p[:,2]); rank=np.empty(len(p),dtype=int);rank[ord0]=np.arange(len(p));aft=[]
for j in range(len(p)):aft.append(int.from_bytes(np.packbits((rank>rank[j])&(sign*sign[j]<0),bitorder='little').tobytes(),'little'))
alt=[];calls=0
def seq(C,P):
 global alt,calls
 calls+=1
 if len(C)>len(alt):alt=C
 if len(alt)==upper or len(C)+P.bit_count()<=len(alt):return
 while P:
  t=P&-P;j=t.bit_length()-1;P^=t;seq(C+[j],univ(C+[j],j))
  if len(alt)==upper:return
# Enumerate in strictly increasing projection order; each prefix determines its candidate set.
def univ(C,j):
 z=aft[j]
 for u in C:z&=adj[u]
 return z
seq([],int.from_bytes(np.packbits(sign!=0,bitorder='little').tobytes(),'little'))
out['forced_sign_alternation']={'attained':len(alt),'angles':list(map(float,p[alt,2])),'exhausted_or_tied_upper':True};np.savetxt(name+'_alt.csv',np.r_[f,p[alt]],delimiter=',',header='x,y,angle',comments='',fmt='%.17g');print(json.dumps(out))
