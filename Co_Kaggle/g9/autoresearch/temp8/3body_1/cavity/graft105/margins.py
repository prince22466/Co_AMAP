from check import *
import mpmath as mp
def go(src,out):
 z=json.loads((out/'results.json').read_text());m=z['nonidentity'][1][2]['details'];dd=read(src,[104,m['donor']]);p=align(dd[104]);q=align(dd[m['donor']]);a,b=m['donor_anchors'];i,j=m['host_anchors'];A=normframe(q,a,b);R=normframe(p,i,j);loc=geom(q,A,q[a,:2]);f=geom(loc[m['donor_indices']],R.T,np.zeros(2));f[:,:2]+=p[i,:2]+((p[j,:2]-p[i,:2])@R-loc[b,:2])@R.T/2;v=verts(f).reshape(-1,2);hull=v[ConvexHull(v).vertices];hb=hullconf(hull,p);xr=xmax_overlap(f,p)
 mp.mp.dps=90;iv=mp.iv;iv.dps=65;sc=10**14
 raw=lambda ar:[[format(float(x),'.17g') for x in t] for t in ar];host=raw(p);motif=raw(f)
 def square(t):
  x,y,a=map(iv.mpf,t);c,s=iv.cos(a),iv.sin(a);return x,y,[(c,s),(-s,c)]
 def bound(S,T):
  x,y,uv=S;xx,yy,vv=T;dx=x-xx;dy=y-yy;arr=[]
  for ux,uy in uv+vv:
   rad=sum(abs(wx*ux+wy*uy) for wx,wy in uv+vv)/2
   gap=rad-abs(dx*ux+dy*uy);arr.append((mp.mpf(gap.a),mp.mpf(gap.b)))
  return (int(mp.floor(min(a for a,b in arr)*sc))-1,int(mp.ceil(min(b for a,b in arr)*sc))+1)
 ms=[square(t) for t in motif];hs=[square(t) for t in host];ev=[]
 for hostid,ss in enumerate(hs):
  bounds=[bound(mm,ss) for mm in ms];L=max(k[0] for k in bounds);U=max(k[1] for k in bounds);assert (L>3e-9*sc)==bool(xr[:,hostid].any())
  if xr[:,hostid].any() or hostid in [i,j]:ev.append(dict(host_id=hostid,max_depth_interval=[L,U],motif_contacts=[dict(donor_id=m['donor_indices'][k],depth_interval=bv) for k,bv in enumerate(bounds) if bv[0]>3e-9*sc]))
 hullhits=np.flatnonzero(hb).tolist();res=dict(finite_pose_scale=sc,intervals_expressed_in='integer multiples of 1e-14 tile width (outward rounded)',definition='positive depth = minimum SAT projection overlap across both unit squares’ four axes; max per original receiver over all incoming tiles',evicted_and_protected_intervals=ev,donor_motif_ids=m['donor_indices'],anchored_hull_ejects=hullhits,convex_hull_blocks_protected_anchors=sorted({i,j}&set(hullhits)),actual_union_ejects=m['removed_ids'],receiver_sha=hashlib.sha256(json.dumps(host).encode()).hexdigest(),donor_registered_text=motif)
 assert sorted(v['host_id'] for v in ev if v['motif_contacts'])==m['removed_ids']
 qh=np.r_[np.delete(p,hullhits,axis=0),f];sd,bb,ck=guard(qh);assert sd is not None
 (out/'matched_hull_geometry.csv').write_bytes(bb)
 if len(qh) in read(src,[len(qh)]):own=verify(group(src,len(qh)),len(qh))
 else:own={k:dict(side=str(int(np.ceil(np.sqrt(len(qh))))),reason='intentional grid fallback') for k in ['decimal','round_trip','default']}
 res['matched_hull_geometry']=dict(n=len(qh),v20=ck,own_s13=own,excess_side=None if own['decimal']['side'] is None else str(sd-DD(own['decimal']['side'])),sha=hashlib.sha256(bb).hexdigest(),valid_anchored_control=not bool(res['convex_hull_blocks_protected_anchors']))
 (out/'margins.json').write_text(json.dumps(res,indent=2));print([(v['host_id'],v['max_depth_interval'][0]/sc) for v in ev],len(qh),res['convex_hull_blocks_protected_anchors'],res['matched_hull_geometry']['excess_side'])
if __name__=='__main__':go(*map(Path,sys.argv[1:3]))
