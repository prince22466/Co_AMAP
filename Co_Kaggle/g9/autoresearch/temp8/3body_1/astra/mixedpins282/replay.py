"""Fixed n273 S6 grain only; outward interval checking of the phase and nine-square partial witness."""
import csv,hashlib,itertools,json,sys
from pathlib import Path
import mpmath as mp
iv=mp.iv;iv.dps=55
Q=iv.mpf;Z=Q(0);one=Q(1);hf=Q('.5');W=Q('16.980')
def mn(a):
 a=list(a);return Q([min(x.a for x in a),min(x.b for x in a)])
def mx(a):
 a=list(a);return Q([max(x.a for x in a),max(x.b for x in a)])
def low(x,d=9):return int((x.a*10**d).a)/10**d if x.a>=0 else (int((x.a*10**d).a)-1)/10**d
def high(x,d=9):return (int((x.b*10**d).b)+1)/10**d if x.b>=0 else int((x.b*10**d).b)/10**d
def zone_extents(v):return (abs(v[2])+abs(v[3]))*v[4]
def tile(x,y,t,k=hf):return [Q(x),Q(y),iv.cos(Q(t)),iv.sin(Q(t)),k]
def raw(src):
 digest=hashlib.sha256(src.read_bytes()).hexdigest();assert digest=='8363c907025b3871f43af2b1226952de93c3c2a35b28a91f702edba7ee7c45e4'
 rows=[]
 with src.open() as f:
  for r in csv.DictReader(f):
   if r['n']=='273':rows.append(r)
   if len(rows)==273:break
 assert len(rows)==273 and [int(r['square_id']) for r in rows]==list(range(273))
 p=[tile(r['x'],r['y'],r['angle']) for r in rows]
 off=[(W-mn(z[k]-zone_extents(z) for z in p)-mx(z[k]+zone_extents(z) for z in p))*hf for k in (0,1)]
 for z in p:z[0]+=off[0];z[1]+=off[1]
 grain={i:z for i,z in enumerate(p) if abs(2*z[2]*z[3])>Q('.01')};assert len(grain)==121
 return digest,grain
def depth(x,y,z):
 px,py,c,s,k=z;dx=x-px;dy=y-py
 return k-mx([abs(dx*c+dy*s),abs(-dx*s+dy*c)])
def pins(grain,phase):
 ax,ay=map(Q,phase);P={}
 for j in range(16):
  for i in range(16):
   for label,z in grain.items():
    dx=i+ax-z[0];dy=j+ay-z[1]
    if abs(dx)>Q('.71') or abs(dy)>Q('.71'):continue
    dp=depth(i+ax,j+ay,z)
    if dp>Q('.03'):
     assert (i,j) not in P;P[i,j]=label
 assert len(P)==104 and len(set(P.values()))==104
 return P
def margin(grain,P,ph):
 a,b=map(Q,ph);return mn(depth(i+a,j+b,grain[l]) for (i,j),l in P.items())
def bounds(grain,P,lo,hi):
 C=list(itertools.product(*zip(lo,hi)));ds=[margin(grain,P,h) for h in C]
 return dict(lo=lo,hi=hi,vertices=C,owner_depth_floors=[low(d) for d in ds],joint_minimum_depth_floor=low(mn(ds)))
def unit_axes(v):return [(v[2],v[3]),(-v[3],v[2])]
def support(v,x,y):return v[4]*(abs(x*v[2]+y*v[3])+abs(-x*v[3]+y*v[2]))
def gap(a,b):
 dx=a[0]-b[0];dy=a[1]-b[1]
 return mx(abs(dx*x+dy*y)-support(a,x,y)-support(b,x,y) for x,y in unit_axes(a)+unit_axes(b))
def folded_bracket(width,deg):
 # Certifies a two-sided bracket for arccos root without calling unguarded float trig.
 g=[]
 for d in deg:
  a=Q(d)*iv.pi/180;g.append((one-Q(width))*(iv.cos(a)+iv.sin(a))-one)
 assert g[0].b<0<g[1].a
 return deg
def run(src):
 digest,G=raw(src);A=('0.98515625','0.98890625');B=('0.9909','0.9945');P=pins(G,A);assert pins(G,B)==P
 distance=iv.sqrt(sum((Q(x)-Q(y))**2 for x,y in zip(A,B)));m1=margin(G,P,A);m2=margin(G,P,B)
 box=bounds(G,P,['.98','.98'],['1','1']);rob=bounds(G,P,['.985768','.988658'],['.989114','.992004'])
 assert box['joint_minimum_depth_floor']>.017 and rob['joint_minimum_depth_floor']>.03
 robw=Q('.989114')-Q('.985768');assert abs(robw-(Q('.992004')-Q('.988658')))<Q('1e-49')
 C=[(i,j,tile(i+Q('.99'),j+Q('.99'),0,Q('.01'))) for i in range(16) for j in range(16)]
 sites=[(2,6),(3,5),(4,4),(4,12),(6,14),(10,2),(12,4),(12,12),(14,10)]
 tiles=[tile(i+Q('.49'),j+Q('.49'),'-.3') for i,j in sites];rec=[]
 for (i,j),v in zip(sites,tiles):
  wall=mn([v[0]-zone_extents(v),v[1]-zone_extents(v),W-v[0]-zone_extents(v),W-v[1]-zone_extents(v)])
  gc=[(gap(v,z),k) for k,z in G.items()];zz,lab=min(gc,key=lambda x:x[0].a);sg=mn(gap(v,z) for _,_,z in C)
  assert wall>Q('.1') and zz>Q('.04') and zz<Q('.13') and sg>Q('.11')
  rec.append(dict(i=i,j=j,nearest_grain_id=lab,minimum_grain_sat_gap_floor=low(zz),minimum_grain_sat_gap_ceiling=high(zz),minimum_phase_cell_sat_gap_floor=low(sg),wall_clearance_floor=low(wall)))
 mutual=mn(gap(a,b) for a,b in itertools.combinations(tiles,2));assert mutual>Q('.2')
 return dict(source='S6 n273 only (reader terminates at donor square 272); box-centered source, 121 fixed tilted units',src_sha256=digest,unchanged_grain_count=121,protected_distinct_marker_and_owner_count=len(P),positions='box [0,16.980]^2',phase_A=A,phase_B=B,phase_distance_floor=low(distance),strict_min_owner_depth_floors=[low(m1),low(m2)],same_point_owner_correspondence=True,owner_triples=[[i,j,P[i,j]] for i,j in sorted(P)],full_phase_box=box,robust_motion_phase_subbox=rob,angle_witness_degrees=dict(fixed=folded_bracket('.02',['1.1815682','1.1815683']),hausdorff_0p03=folded_bracket('.003346',['.1926796','.1926797'])),candidate_recipe='center=(i+0.49,j+0.49), all bearings -0.3 radians, unit side. The 152 historic upright units are not placed, constrained or refitted.',candidate_count=len(tiles),candidate_checks=rec,mutual_sat_gap_floor=low(mutual),tested_pairs=dict(grain_vs_candidate=9*121,candidate_pairs=36,phase_cells_vs_candidate=9*256),decision='compatible nine under double phase and whole phase-window filter, not an n282 layout; no full-count fit or score')
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),indent=2))
