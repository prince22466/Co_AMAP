"""Independent exact proof reader: rational stripe sweep, projection SAT, and signed halfspace chord intervals."""
import sys,itertools,json,math,hashlib,csv
from fractions import Fraction as Q
from pathlib import Path
from collections import Counter
import transfer_patch as verifier
one=Q(1);H=Q(1,2);D=Q(13,20);L=Q(469,100)
def sq(r,x,y):
 a,b,k,*_=r;c,s=Q(a,k),Q(b,k);assert c*c+s*s==1
 return x,y,c,s
def vec(p,q):return p[0]-q[0],p[1]-q[1]
def dot(p,q):return p[0]*q[0]+p[1]*q[1]
def cross(p,q):return p[0]*q[1]-p[1]*q[0]
def corners(q):
 x,y,c,s=q
 return [(x+H*(i*c-j*s),y+H*(i*s+j*c)) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]]
def edges(P):return list(zip(P,P[1:]+P[:1]))
def gaps(P,R):
 for a,b in edges(P)+edges(R):
  u=vec(b,a);n=(-u[1],u[0]);v=[dot(n,x) for x in P];w=[dot(n,x)for x in R]
  yield max(min(v)-max(w),min(w)-max(v))
def signed(rows):
 tiles=[sq(r,Q(r[3],32),Q(r[4],32))for r in rows];U=list(itertools.product([D,one],repeat=2));lines=set()
 # Ax+By=C: define with integer-translated tile edges directly from vertices.
 images=[];dirs=range(-2,3)
 for t in tiles:
  im=[]
  for i,j in itertools.product(dirs,repeat=2):
   P=[(x+i,y+j)for x,y in corners(t)]
   if any(max(x[k] for x in P)<=D or min(x[k] for x in P)>=1 for k in (0,1)):continue
   im.append(P)
   for a,b in edges(P):
    u=vec(b,a);n=(-u[1],u[0]);h=dot(n,a);v=[dot(n,x)-h for x in U]
    if min(v)<0<max(v):lines.add((n[0]/n[1],h/n[1])) # y=t-s*x, slopes finite.
  images.append(im)
 S=sorted(lines|{(Q(0),D),(Q(0),one)});xs={D,one}
 for (a,b),(c,d) in itertools.combinations(S,2):
  if a==c:continue
  x=(b-d)/(a-c);y=b-a*x
  if D<x<1 and D<=y<=1:xs.add(x)
 area=Counter();samples=0;min_gap=None
 for x0,x1 in zip(sorted(xs),sorted(xs)[1:]):
  xx=(x0+x1)/2;ht=sorted({b-a*xx for a,b in S if D<=b-a*xx<=1})
  for lo,hi in zip(ht,ht[1:]):
   p=(xx,(lo+hi)/2);ids=[]
   for im in images:ids.append(sum(all(cross(vec(b,a),vec(p,a))>0 for a,b in edges(P))for P in im))
   ky=','.join(map(str,ids));area[ky]+=(hi-lo)*(x1-x0);samples+=1
 return dict(areas={k:str(a)for k,a in sorted(area.items())},min_deficit=min(len(tiles)-sum(map(int,k.split(',')))for k in area),probe_strips=len(xs)-1,samples=samples)
def seq(r):
 xx,yy=Q(r[3],32),Q(r[4],32);c,s=Q(r[0],r[2]),Q(r[1],r[2]);h=(abs(c)+abs(s))/2
 return [(xx+i,yy+j)for i in range(math.ceil(h-xx),math.floor(L-h-xx)+1)for j in range(math.ceil(h-yy),math.floor(L-h-yy)+1)]
def chord(q,d,k):
 x,y,c,s=q
 if d:x,y,c,s=y,x,s,c
 p=k-x;ints=[]
 for a,b in [(c,s),(-s,c)]:
  hh=sorted([(H-a*p)/b,(-H-a*p)/b]);ints.append([y+hh[0],y+hh[1]])
 a=max(i[0]for i in ints);b=min(i[1]for i in ints)
 return (a,b)if a<b else None
def check(o):
 load=lambda p:json.loads((o/p).read_text());z=load('synth.json');j=load('lifts.json');lower=load('lower.json')['best'];srows=[]
 for item in z['kept']+[z['adversarial_false_union']]:
  sr=signed(item['tiles']);assert sr['areas']==item['proof']['signed_occupancy_areas'] and sr['min_deficit']==item['proof']['minimum']
  assert sum(map(Q,sr['areas'].values()))==(1-D)**2;srows.append(sr)
 assert all(r['min_deficit']==1 for r in srows[:-1]) and srows[-1]['min_deficit']==0
 cells=load('partition.json')['partition'];P=[]
 for t in cells:
  pp=[tuple(map(Q,a))for a in t['polygon']];p=tuple(map(Q,t['test']))
  assert all(D<=v<=1 for a in pp for v in a)
  assert all(cross(vec(b,a),vec(x,a))>=0 for a,b in edges(pp)for x in pp)
  assert all(cross(vec(b,a),vec(p,a))>0 for a,b in edges(pp));ar=sum(cross(a,b)for a,b in edges(pp))/2
  assert ar==Q(t['area'])>0;P.append(pp)
 assert all(max(gaps(p,r))>=0 for p,r in itertools.combinations(P,2));assert sum(Q(c['area'])for c in cells)==(1-D)**2
 counts=Counter();min_geom=None;min_phase=one;min_cap=one;min_pair=one;max_slope=Q(0)
 for e in j['patterns']:
  a,b=e['tiles'];pairs=set(tuple(map(str,[*x,*y])) for x,y in itertools.product(seq(a),seq(b)))
  assert len(pairs)==len(e['states'])==81
  for s in e['states']:
   key=tuple(s['i']);assert key in pairs;pairs.remove(key);x,y,u,v=map(Q,key);q=[sq(a,x,y),sq(b,u,v)];verts=list(map(corners,q));sep=max(gaps(*verts));min_pair=min(min_pair,abs(sep));counts[s['type']]+=1
   assert (sep<0)==(s['type']=='two_tilted_overlap')
   if sep<0:continue
   d,f,cap,sub=s['cut'];f=Q(f);assert L-4<f<1;min_phase=min(min_phase,f-(L-4),1-f)
   for i in range(4):
    k=f+i;min_phase=min(min_phase,*[abs(v[d]-k)for t in verts for v in t])
    occ=sorted(t for b0 in q if(t:=chord(b0,d,k)) is not None)
    if len(occ)==2:assert occ[0][1]<=occ[1][0]
    ys=[(0,0)]+occ+[(L,L)];lengths=[b0[0]-a0[1]for a0,b0 in zip(ys,ys[1:])]
    assert all(t>=0 for t in lengths) and sum(map(math.floor,lengths))==sub[i]
    min_cap=min(min_cap,*[math.floor(t)+1-t for t in lengths])
   assert sum(sub)==cap<=14
   for _,_,c,ss in q:max_slope=max(max_slope,abs(c/ss),abs(ss/c))
  assert not pairs
 assert counts=={'two_tilted_overlap':528,'certified_fixed_lift_exclusion':768}
 guard=min(min_phase,min_cap/(2*max_slope))/2;assert guard>0
 rr=list(csv.DictReader((o/'lower.csv').open()));e=j['patterns'][lower['pattern']]
 low=[sq(e['tiles'][i],Q(r['x']),Q(r['y'])) if i<2 else (Q(r['x']),Q(r['y']),one,Q(0)) for i,r in enumerate(rr)]
 assert [str(u) for t in low[:2]for u in t[:2]]==lower['i'] and all(abs(float(rr[i]['angle'])-math.atan2(float(t[3]),float(t[2])))<2e-15 for i,t in enumerate(low))
 pp=list(map(corners,low));gw=min(min(x,L-x)for P0 in pp for v in P0 for x in v);gp=min(max(gaps(P0,R)) for P0,R in itertools.combinations(pp,2));assert min(gw,gp)>0
 for name,n,receipt in [('lower.csv',16,lower),('positive_5.csv',5,load('positive.json'))]:
  bs=(o/name).read_bytes();assert verifier.verify(bs,n)==receipt['v20'] and hashlib.sha256(bs).hexdigest()==receipt['sha256']
 out=dict(signed_checks=srows,partition_min_area=str(min(Q(c['area'])for c in cells)),pairwise_cell_interior_disjoint=True,all_lifts=dict(counts),min_absolute_tilt_pair_signed_SAT_gap=str(min_pair),min_test_phase_to_wall_or_vertex_event=str(min_phase),minimum_distance_of_free_chord_to_next_integer=str(min_cap),max_chord_endpoint_abs_slope=str(max_slope),all_certificates_permit_generic_phase_perturbation_less_than=str(guard),physical_max_across_exact_kept_patterns=16,lower_nominal_min_wall_gap=str(gw),lower_nominal_min_pair_SAT_gap=str(gp),lower_v20=lower['v20'],own_count_grid16=4)
 (o/'checks.json').write_text(json.dumps(out,indent=2));print('independent verified',counts,'phase guard',guard,'lower slack',gw,gp)
if __name__=='__main__':check(Path(sys.argv[1]))
