"""Conservative interval covers for *all* arclength phases on specified fixed curves. Numeric enclosures, disjoint shells relaxed."""
import numpy as np,json,sys
from pathlib import Path
from loop import configs,quarter,L
from pilot import margin,half
EPS=2e-8
def ring(cfg,N=2048):
 R,r,bow,phase,cx,cy,spin=cfg;q=R-r;ql=2*q+r*np.pi/2;P=4*ql;dt=P/N;halfdt=dt/2;radius=np.sqrt(1+(bow*np.pi/q)**2)*halfdt;eta=max(1/r,2*abs(bow)*np.pi**2/q**2)*halfdt
 p=[]
 for i in range(N):
  u=(i+.5)*dt;j=int(u//ql);xy,v=quarter(R,r,u-j*ql,bow);a=np.deg2rad(spin)+j*np.pi/2;co,si=np.cos(a),np.sin(a);xy=np.array([[co,-si],[si,co]])@xy+[L/2+cx,L/2+cy];ang=np.arctan2(v[1],v[0])+a;p.append([*xy,ang])
 p=np.array(p);wall=np.min(np.minimum(p[:,:2],L-p[:,:2])-half(p[:,2,None]),1);valid=np.where(wall+radius+.5*eta+EPS>=0)[0];v=p[valid];m=len(v)
 # For each possible first retained bin, bound the longest initial consecutive run whose every member conflicts with it.
 # dproj changes by <=2rho + ||d_mid||*eta; support term .5+h(a-b) changes by <=eta.
 forwards=np.arange(min(m,int(2.6*N/P)+10));end=[]
 for i in range(m):
  w=v[(i+forwards)%m];a=np.broadcast_to(v[i],w.shape);D=np.linalg.norm(w[:,:2]-a[:,:2],axis=1);upper=margin(a,w)+2*radius+(D+1)*eta+EPS;bad=np.where(upper>=0)[0];end.append(int(i+(bad[0] if len(bad) else len(w)))) # exclusive
 end=np.array(end);base_end=end.copy();end=np.r_[end,end+m]
 # Ordered mandatory-gap bound wrapped over the whole circle. If a tile is in retained bin i,
 # the next (distinct) center clockwise must occur in the first non-excluded bin e[i] or later.
 # If its location is only known to be >=k, use min_{j>=k} e[j], a monotone safe relaxation.
 ee=np.r_[base_end,base_end+m,base_end+2*m];ee=np.r_[ee,3*m+10000];suffix=np.minimum.accumulate(ee[::-1])[::-1]
 startv=np.arange(m);at=base_end.copy();count=1
 while np.any(at<=startv+m):
  count+=1; at=suffix[np.minimum(at,len(suffix)-1)]
 cyc=count-1;worst_gap=int(np.min(at-startv-m))
 def partition(i):
  s=i;stop=i+m;cs=[]
  while i<stop:
   j=min(int(end[i]),stop);k=i+1
   while k<j:j=min(j,int(end[k]));k+=1
   if i==j:raise ValueError('single bin failed')
   cs.append([i-s,j-s]);i=j
  return cs
 best,start=min(((partition(s),s) for s in np.linspace(0,m-1,min(250,m),dtype=int)),key=lambda t:len(t[0]));caps=[]
 for a,b in best:
  ids=(start+np.arange(a,b))%m;ii,jj=np.triu_indices(len(ids));p1,p2=v[ids[ii]],v[ids[jj]];delta=np.linalg.norm(p1[:,:2]-p2[:,:2],axis=1);up=margin(p1,p2)+2*radius+(delta+1)*eta+EPS
  if len(up) and np.max(up)>=0:raise ValueError('unproved cap')
  caps.append(float(np.max(up)))
 return dict(total_bins=N,retained=m,midpoint_movement_radius=radius,angle_radius=eta,clique_bound=len(best),ordered_cyclic_bound=cyc,min_forbidden_cycle_excess_bins=worst_gap,bound=min(len(best),cyc),strictest_max_upper=max(caps),max_ruled_wall_margin=float(np.max((wall+radius+.5*eta+EPS)[np.setdiff1d(np.arange(N),valid)])) if len(valid)<N else None,first=int(start),sizes=[int(b-a) for a,b in best])
def run(name,N):
 rc=[ring(c,N) for c in configs[name]];out=dict(profile=name,center=1,curves=rc,continuous_profile_cap=1+sum(c['bound'] for c in rc));Path(f'cont_{name}.json').write_text(json.dumps(out,indent=2));print(name,out['continuous_profile_cap'],[(x['bound'],x['strictest_max_upper']) for x in rc],flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
