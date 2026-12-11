"""Small-split support/sign check; no new poses. Reuses pinned switch68 exact arithmetic."""
import hashlib,importlib.util,json,sys
from pathlib import Path
src,helper=map(Path,sys.argv[1:]);raw=helper.read_bytes()
if hashlib.sha256(raw).hexdigest()!='dc517f52a0e48174530679e57659a41e49accc2c7fc51efb4021cb4fb2f2682a':raise ValueError('switch68 proof.py hash')
sp=importlib.util.spec_from_file_location('switch68_source',helper);q=importlib.util.module_from_spec(sp);sp.loader.exec_module(q)
Q,P,W,need=q.Q,q.P,q.W,q.need
base=q.run(src);h=Q(1)/8;r=1/P;a=(W-8)/P-Q(1)/2;delta=2*a+P-Q(3)/2
# x half + y half of a world-square become a diamond radius r in (s,t).
# all translated bank squares contain their original squares eroded by h on every side.
rEff=(1-2*h)*r
# absolute normal coordinate difference between a relevant sparse A/B and bank tooth center.
dt=Q(1)/2+2*r+2*a-1
# exact formula for the mandatory s separation vs an eroded tooth. Other axes do not separate below it.
sep=1+rEff-dt
need(0<dt<Q(1)/2+rEff and 0<sep<Q(1)/2+rEff,'eroded SAT branch')
rad=r-sep
need(rad==delta+P*h and rad<Q('.195'),'expanded window')
# All orientations are fixed. Inward-only tooth normal motion cannot increase |dt|.
dsLo=r-rad-P*h;dsHi=r+rad+P*h;dtLo=dt-P*h
need(0<dsLo and dsHi<Q(1)/2+r and 0<dtLo and dt<Q(1)/2+r,'s or t axis could separate')
need(max(dt-dsLo,dsHi-dtLo)<1+r,'wrong diagonal sign could separate')
need(2*h<1,'source-adjacent transverse projections need strict overlap')
need(0<W-(8+1/P)<Q('.073'),'box allowance')
# Every NW row begins at the left wall and column at the top; SE vice versa.
def staircase(k):
 rows={(i,j)for i in range(k)for j in range(k-i)} # depths from respective anchored outer walls.
 need(all(all((u,j)in rows for u in range(i+1))and all((i,v)in rows for v in range(j+1))for i,j in rows),'missing anchored chain')
 return len(rows)
rel=3-2*P-2*delta # gap after maximally open A_i/A_i+2 windows
need(rel/P>Q('.09685')and rel>Q('.13697'),'relative lever')
print(json.dumps(dict(source_assessment=base['source'],width='8.780',bank_population=[staircase(6),staircase(7)],
    allowed_independent_per_coordinate_motion=str(h),old_capture_halfwidth=str(delta),preliminary_eroded_window_halfwidth=str(rad),
    signed_tangent_distance_range=[str(dsLo),str(dsHi)],signed_normal_distance_range=[str(dtLo),str(dt)],
    sum_of_world_face_advances_needed_in_best_switch=str(rel/P),sum_of_allowed_favorable_advances=0,
    new_capture_halfwidth_upper=str(delta),dense_cap=base['generous_dense_upper'],restricted_total_cap=base['scoped_total_upper'],
    fixed_dense_and_sparse_tracks=True,box_size_unchanged=True,bank_tiles_never_rotated=True,new_poses_generated=False),indent=2))
