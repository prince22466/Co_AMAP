"""One fixed-130 partial; certify the capacity of an arbitrary exactly upright refill, without placing any."""
from replay import *
NINE=[(2,6),(3,5),(4,4),(4,12),(6,14),(10,2),(12,4),(12,12),(14,10)]
SCALE=10**10
EDGE=169800000000
def inward_low(x):
 # strict rational upper bound for interval's supremum, in units of 1/SCALE. All clipped nonnegative.
 return int((x.b*SCALE).b)+1
def inward_hi(x):
 # strict rational lower bound for interval's infimum. Use only on positive clipped intervals.
 return int((x.a*SCALE).a)-1
def slice_interval(z,t,cross):
 # cross=1 for horizontal lines, 0 for vertical. Each world-material SAT strip gives an
 # interval in the longitudinal coordinate. Robust common chord over t in small phase neighborhood.
 along=1-cross;cnt=z[:2];dt=t-cnt[cross];lower=[Q(0)];upper=[W]
 for n in unit_axes(z):
  a=n[along];assert abs(a)>Q('.1')
  b=n[cross]*dt
  v=( -hf-b)/a+cnt[along];w=(hf-b)/a+cnt[along]
  lower.append(mn([v,w]));upper.append(mx([v,w]))
 l=mx(lower);r=mn(upper)
 if r.a<=l.b or r.a<=0:return None
 il,ir=inward_low(l),inward_hi(r)
 return None if ir<=il else (il,ir)
def per_line(T,t,cross):
 chords=sorted(h for z in T if(h:=slice_interval(z,t,cross)) is not None)
 merged=[]
 for a,b in chords:
  assert 0<=a<b<=EDGE
  if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
  else:merged.append([a,b])
 fixed=sum(b-a for a,b in merged);new=sum(b-a for a,b in chords)
 gaps=[r-l for l,r in zip([0]+[v[1] for v in merged],[v[0] for v in merged]+[EDGE])]
 return dict(occupied_segments=len(merged),individually_counted_chords=len(chords),individual_chord_lower_sum_1e10=new,occupied_union_lower_1e10=fixed,free_upper_1e10=EDGE-fixed,whole_line_floor_upper=(EDGE-fixed)//SCALE,component_floor_upper=sum(g//SCALE for g in gaps),free_component_lengths_upper_1e10=gaps)
def calc(src):
 digest,G=raw(src);T=list(G.values())+[tile(i+Q('.49'),j+Q('.49'),'-.3') for i,j in NINE]
 assert len(T)==130
 # Same two registered pin witnesses plus scalar 0.990 on both directions. No additional phase search.
 phases={'H':['.990','.98890625','.9945'],'V':['.990','.98515625','.9909']};R=[];eps=Q('.00000001')
 for axis,ph in phases.items():
  for p in ph:
   q=Q(p);phase=Q([q.a-eps,q.b+eps]);assert phase.a>W-16 and phase.b<1
   lines=[per_line(T,phase+i,1 if axis=='H' else 0) for i in range(16)]
   occ=sum(l['occupied_union_lower_1e10'] for l in lines);free=16*EDGE-occ
   R.append(dict(axis=axis,phase=p,robust_transverse_halfwidth='0.00000001',total_intercepted_length_lower_1e10=occ,total_free_length_upper_1e10=free,total_chord_floor_upper=free//SCALE,sum_line_floor_upper=sum(l['whole_line_floor_upper'] for l in lines),sum_free_component_floor_upper=sum(l['component_floor_upper'] for l in lines),lines=lines))
 # Positive control only: remove the nine from the SAME analytic certificate.
 # The known S6 archive already carries 152 upright exterior units, so any upper
 # below 152 here would falsify the method. We never search for an upright center.
 q=Q('.990');rob_phase=Q([q.a-eps,q.b+eps]);positive={}
 for k,cross in [('H',1),('V',0)]:
  yy=[per_line(list(G.values()),rob_phase+i,cross) for i in range(16)]
  positive[k]=sum(l['component_floor_upper'] for l in yy);assert positive[k]>=152
 best=min(r['sum_free_component_floor_upper'] for r in R)
 assert best<152
 return dict(source_sha256=digest,grain_only_known_152_positive_control_caps=positive,partial='same centered 121 fixed S6 grain and same 9 fixed tilted squares as replay.py',wanted_upright=152,arithmetic_units=10000000000,tested=len(R),best_residual_upright_cap=best,best_total_cap_this_exact_fixed_partial=130+best,short_of_target=152-best,checks=R)
if __name__=='__main__':print(json.dumps(calc(Path(sys.argv[1])),indent=2))
