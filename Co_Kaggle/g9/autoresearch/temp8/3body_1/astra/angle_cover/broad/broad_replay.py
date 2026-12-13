"""Standard-library verification and reporting of the combined structural exclusions.
Usage: python -O broad_replay.py combined_certificate.json.gz
"""
import gzip,json,sys,math
from fractions import Fraction as F
import certificate as cert
import slab_coverage as slab
def merge(x):
 out=[]
 for a,b in sorted(x):
    if out and a<=out[-1][1]:out[-1][1]=max(b,out[-1][1])
    else:out.append([a,b])
 return out
def gap(x):
 a=F(0);out=[]
 for y,z in x:
    if a<y:out.append((a,y))
    a=z
 if a<F(27,64):out.append((a,F(27,64)))
 return out
def deg(t):return 2*math.degrees(math.atan(t))
EXPECTED={
 (190,'strips alone'):[('123/8192','91/1024')],
 (190,'strips + 2D cover'):[('123/8192','41/1000'),('11/250','9/200')],
 (219,'strips alone'):[('135/8192','83/1024')],
 (219,'strips + 2D cover'):[('135/8192','33/1000'),('7/200','37/1000'),('19/500','39/1000'),('1/25','41/1000')]
}
def verify(fn):
 cert.require(F(27,64)**2+2*F(27,64)>1,'angular domain does not include 45°')
 with gzip.open(fn,'rt') as f:obj=json.load(f)
 sr=obj['slabs'];br=obj['blocks'];slab.check(sr)
 for row in br:cert.require(cert.replay(row)==row['bound'],'block bound mismatch')
 for n,L in [(190,F('13.992')),(219,F('14.990'))]:
    sl=[[F(r[1]),F(r[2])] for r in sr if F(r[0])==L and r[4]<n]
    cl=[[F(r['lo']),F(r['hi'])] for r in br if F(r['L'])==L and r['bound']<n]
    for name,v in [('strips alone',sl),('strips + 2D cover',sl+cl)]:
        holes=gap(merge(v))
        cert.require(holes==[(F(a),F(b)) for a,b in EXPECTED[(n,name)]],"unresolved gap set mismatch")
        print('n=%d %s: %d open intervals; %.6f degrees unresolved'%(n,name,len(holes),sum(deg(b)-deg(a) for a,b in holes)))
        for a,b in holes:print('   ',str(a),str(b),'(%.5f to %.5f degrees)'%(deg(a),deg(b)))
 print('%d strip and %d two-dimensional certificates replayed.'%(len(sr),len(br)))
if __name__=='__main__':verify(sys.argv[1])
