"""Inscribed exact-decimal source obstacles and common rational scanline components."""
import csv, io,sys,hashlib
from decimal import Decimal
import mpmath as mp
iv=mp.iv;iv.dps=65;Q=iv.mpf
S=10**6;H=6881950;D=707100
with open(sys.argv[1],'rb') as f:
 h=f.readline();R=[]
 for line in f:
  if line.split(b',',2)[1]==b'174':R.append(line)
  if len(R)==174:break
B=h+b''.join(R);assert hashlib.sha256(B).hexdigest()=='847d709485d303554837bb3de5dd77c931d53cd113f9f2cc378ae72caacee311'
rows=list(csv.DictReader(io.StringIO(B.decode())));C=[]
for r in rows:
 if r['angle']=='0.0':continue
 X,Y=(round(Decimal(r[p])*S) for p in ('x','y')); assert X==Y
 dx=Q(X)/S-Q(r['x']);dy=Q(Y)/S-Q(r['y']);c=iv.cos(Q(r['angle']));s=iv.sin(Q(r['angle']));M=max(abs(c),abs(s))
 assert max(abs(c*dx+s*dy), abs(-s*dx+c*dy))+Q(D)/S*M<Q('.5')
 C.append(X)
assert len(C)==16;print(*C)
for phase in (770000,990000):
 F=[]
 for k in range(13):
  z=-H+phase+k*S; span=[(X-(D-abs(z-X)-1),X+(D-abs(z-X)-1)) for X in C if abs(z-X)+1<D]
  a=-H
  for x,y in sorted(span):
   if x-a>=S: F.append((a,x,z))
   a=max(a,y)
  if H-a>=S:F.append((a,H,z))
 assert sum((b-a)//S for a,b,z in F)==158
 print(len(F));print('\n'.join(' '.join(map(str,f)) for f in F))
