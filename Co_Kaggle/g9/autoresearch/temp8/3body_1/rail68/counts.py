"""Scalar-only arithmetic screen. Not geometric realizations."""
from math import sqrt,ceil
from pathlib import Path
import json, hashlib
f=(Path(__file__).resolve().parents[2]/'s13_scalar_spans_only.csv')
digest=hashlib.sha256(f.read_bytes()).hexdigest()
assert digest=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
L={int(n):float(v) for n,v in (l.split(',') for l in f.read_text().splitlines()[1:])}
hits=[]
for a in range(1,23):
 for b in range(a,46-a):
  for delta in sorted(set([.5,(a*sqrt(2))%1/2+.5,(b*sqrt(2))%1/2+.5])):
   A=ceil(a*sqrt(2)+2-2*delta-1e-10)-1
   B=ceil(b*sqrt(2)+2-2*delta-1e-10)-1
   D=a*b-A*B//2
   if D<1:continue
   w=(a+b)/sqrt(2);k=ceil(w-delta-1e-10)
   H=0;C=[]
   if k<1:continue
   for m in range(k,32):
    for n in range(m*m+1,min(m*m+D,1000)+1):
     if L[n]>m+delta+1e-8:
      H+=(L[n]-m-delta)/sqrt(n)
      C.append(n)
   if H>=.002:hits.append(dict(a=a,b=b,delta=delta,A=A,B=B,D=D,span=w,gain_if_real=H,affected=C))
assert len(hits)==17
print(json.dumps(dict(scalar_sha256=digest,optimistic=hits),indent=2))
