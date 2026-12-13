import csv,io,sys,itertools,json,hashlib
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from transfer_patch import verify,group
from certify import f,D,L
def main(o,src):
 raw=[(F(2*i+1,2)+D*(i>=f[j]),F(2*j+1,2)+D*(j>=f[i]),0)for i,j in itertools.product(range(6),repeat=2)]+[(F(k)+D/2,F(k)+D/2,1)for k in (2,4)]
 # SAT on coordinate or +/- diagonal normals. The relevant radii are rational except diamond-on-wall halfwidth sqrt(1/2).
 # r_lo < sqrt(1/2) < r_hi: all non-axis distances are separated with explicit exact margin.
 rlo=F(70710678,10**8);rhi=F(70710679,10**8);assert rlo*rlo<F(1,2)<rhi*rhi
 def gap(p,q,r):
  x=abs(p[0]-q[0]);y=abs(p[1]-q[1]);n=p[2]+q[2]
  if n==0:return max(x,y)-1
  if n==2:return x+y-2*r
  return max(max(x,y)-F(1,2)-r,x+y-1-r)
 bad=[];minlower=100;poslower=100
 for i,j in itertools.combinations(range(38),2):
  lo=gap(raw[i],raw[j],rhi);hi=gap(raw[i],raw[j],rlo)
  if hi<0:bad.append([i,j,str(hi)])
  else:
   assert lo>=0;minlower=min(minlower,lo)
   if raw[j][2]:poslower=min(poslower,lo)
 assert len(bad)==1 and bad[0][:2]==[14,21];wall=min(min(x,y,L-x,L-y)-(rhi if a else F(1,2))for x,y,a in raw);assert wall==0
 keep=[p for k,p in enumerate(raw)if k!=21]
 st=io.StringIO();w=csv.writer(st,lineterminator='\n');w.writerow(['id','n','square_id','x','y','angle'])
 def fmt(x):return str(Decimal(x.numerator)/Decimal(x.denominator))
 for i,(x,y,a) in enumerate(keep):w.writerow([37*36//2+i,37,i,fmt(x),fmt(y),'0.7853981633974483' if a else '0'])
 b=st.getvalue().encode();rc=verify(b,37);assert all(r['side'] is None and 'undecidable' in r['reason'] for r in rc.values())
 own=verify(group(src,37),37);(o/'exact37.csv').write_bytes(b);j=dict(frozen_bad_pairs_signed_sep_scaled_axis=bad,all_other_pairs_nonoverlap=True,minimum_fixed_diamond_pair_gap_lower_nonunit_normal=str(poslower),wall_min=str(wall),sha256=hashlib.sha256(b).hexdigest(),v20=rc,own_n37=own,achieved_fixed_exterior_count=37)
 (o/'exact37.json').write_text(json.dumps(j,indent=2));print(rc,own)
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
