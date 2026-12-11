"""Conservative touching-allowed conflict relaxation of the literal finite pose pool."""
from decimal import Decimal as D, ROUND_HALF_EVEN
from fractions import Fraction as F
from functools import lru_cache
import numpy as np,math,json,gzip,itertools
Q=10**6; L=F('10.707107781186556'); T=math.ceil(2*L*Q);G=200*Q # 2*0.000100*Q^2
def rounded(x):return int((D(x)*Q).quantize(D(1),rounding=ROUND_HALF_EVEN))
@lru_cache(None)
def axis(t):
 a=F(t,Q);need(abs(a)<=F(4,5),'angle range')
 co=sum((-1)**k*a**(2*k)/math.factorial(2*k)for k in range(8));si=sum((-1)**k*a**(2*k+1)/math.factorial(2*k+1)for k in range(8));need(F(4,5)**16/math.factorial(16)<F(1,10**11),'Taylor')
 return int(round(co*Q)),int(round(si*Q))
def need(k,m):
 if not k:raise ValueError(m)
def build(p):
 h=[tuple(z)for z in p['host']];tmp=h+[tuple(z[:3])for z in p['candidates']];D0={};orig=[];member=[]
 for k,z in enumerate(tmp):
  K=tuple(map(rounded,z));j=D0.get(K)
  if j is None:j=len(orig);D0[K]=j;orig.append(K);member.append([])
  member[j].append(k)
 need(len(set(tuple(map(rounded,z))for z in h))==104 and all(member[k][0]==k for k in range(104)),'host vertices')
 P=np.array([[x,y,*axis(t)]for x,y,t in orig],dtype=np.int64);N=len(P);H=np.abs(P[:,2])+np.abs(P[:,3]);q=10**6;assert np.max(np.abs(P[:,:2]))<14*q
 masks=[];rep=[min(s)for s in member]
 for n,(x,y,c,s)in enumerate(P):
  dx=x-P[:,0];dy=y-P[:,1];C=P[:,2];S=P[:,3];mx=np.maximum.reduce([abs(dx*c+dy*s),abs(-dx*s+dy*c),abs(dx*C+dy*S),abs(-dx*S+dy*C)])
  bound=q*q+abs(c*C+s*S)+abs(s*C-c*S);physical=(2*mx<bound-G)
  window=((2*abs(dx)+H[n]+H>T+10)|(2*abs(dy)+H[n]+H>T+10))
  hit=physical|window;hit[n]=False;packed=np.packbits(hit,bitorder='little');masks.append(int.from_bytes(packed.tobytes(),'little'))
 return P,masks,member,tmp
def bits(x):
 while x:
  lo=x&-x;yield lo.bit_length()-1;x^=lo
def greedy_color_upper(vmask,adj):
 # Upper bound on independent newcomers = cliques in an explicit conservative collision graph.
 c=[];M=vmask
 while M:
  i=(M&-M).bit_length()-1;M^=1<<i
  for k,(g,nbr)in enumerate(c):
   if (nbr>>i)&1:c[k]=(g|1<<i,nbr&adj[i]);break
  else:c.append((1<<i,adj[i]))
 return c
def hi(p):
 N=len(p);H=np.zeros((N,3))
