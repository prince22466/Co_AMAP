from go import *
import importlib.util
def main(src,out):
 spec=importlib.util.spec_from_file_location('support_frame',Path(__file__).parent.parent/'roles123/frame.py');fh=importlib.util.module_from_spec(spec);spec.loader.exec_module(fh)
 z=json.loads((out/'plan.json').read_text());rr=[json.loads((out/f'arm_{k}.json').read_text()) for k in (0,1)];source=read(src,[303])[303];n=len(source);old,weak=graph(source)
 def deg(g):
  a=np.zeros(n,dtype=int)
  for i,j in g:a[i]+=1;a[j]+=1
  return np.bincount(a).tolist()
 dg=deg(old);endpoints=[]
 for path,p in [(None,source)]+[(s,read(s,[303])[303]) for s in sorted([*out.glob('endpoint_*.csv'),*out.glob('polished_*.csv')])]:
  f,d=fh.exactish(p);side,alpha=f;g,gw=graph(p);hist=deg(g);r=dict(file=path.name if path else 'S13 source',side=length(p),best_rigid_frame_side=side,rotation_relative_square_deg=float(np.rad2deg((alpha+np.pi/4)%(np.pi/2)-np.pi/4)),interior_contacts=len(g),degree_hist=hist,different_even_after_relabeling=hist!=dg)
  if side<float(z['incumbent']['decimal']['side'])-1e-10:
   q=fh.rot(p,alpha);b=serialize(q);v=verify(b,n);r['potential_rotation_v20']=v
   if all(t['reason']=='ok' and DD(t['side'])<DD(z['incumbent']['decimal']['side']) for t in v.values()):r['offer_file']='rotation_'+str(len(endpoints))+'.csv';(out/r['offer_file']).write_bytes(b)
  endpoints.append(r)
 def maxarea(a,b):
  a=np.array(a);d=np.array(b)-a;ts=[0.,1.];k=np.prod(d)
  if k<0:ts.append(np.clip(-(a[0]*d[1]+a[1]*d[0])/(2*k),0.,1.))
  return max(float(np.prod(a+t*d)) for t in ts)
 fi=np.array(z['fixture']['initial']);(out/'fixture_source.csv').write_bytes(serialize(fi));fi[3,:2]=z['fixture']['moving_centers'][-1];(out/'fixture_end.csv').write_bytes(serialize(fi));dims=z['fixture']['dims'];mx=max(maxarea(a,b) for a,b in zip(dims,dims[1:]));assert mx**.5<4.100004
 # Place at the starting lower-left registration from the fixture, matching all segment endpoints.
 allowed=[3.100004-mx**.5+.5,.1+mx**.5-.5];Xs=[.6,1.600002,2.600004];possible=max(Xs[0]-allowed[0],allowed[1]-Xs[-1],max(np.diff(Xs))/2);assert possible<1
 # Real paired motion uses linear W,H; comparator can be granted rectangle-equivalent area at EVERY instant. Compute maximum excess.
 inflation=[]
 for ar in rr[1]['rows']:
  if not ar['completed']:continue
  ar0=rr[0]['rows'][ar['i']];ws=[np.repeat(z['registered_start_side'],2)]+[v['wall'] for v in ar['stages'][:5]];lin=[z['registered_start_side']]+[v['wall'][0] for v in ar0['stages'][:5]]
  excess=[]
  for a,b,s,t in zip(ws,ws[1:],lin,lin[1:]):
   # Difference of rectangular and square area is quadratic; equal endpoints, extrema at 1/2.
   excess.append(float(np.prod((np.array(a)+b)/2)-((s+t)/2)**2))
  inflation.append([ar['i'],max(excess),max(excess)/z['registered_start_side']**2])
 f=dict(initial_near_pairs=len(old),fixture_max_equal_area_square_width_even_between_knots=mx**.5,fixture_max_nearest_blocker_xdistance_when_crossing_midline=possible,finite_returned_endpoints=endpoints,excursion_interknot_rectangle_area_advantage_vs_linearly_interpolated_square=inflation)
 (out/'diagnosis.json').write_text(json.dumps(f,indent=2));print(mx**.5,possible,[(k['file'],k['best_rigid_frame_side'],k['rotation_relative_square_deg']) for k in endpoints if k['file'].startswith('polished')])
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
