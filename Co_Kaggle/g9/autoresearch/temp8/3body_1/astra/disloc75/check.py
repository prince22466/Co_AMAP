"""Replays frozen decimal/round-trip/default witnesses, winding and geometric preflight."""
from experiment import *
for name,ds in [('diagonal',A),('offset',B)]:
 rec=json.load(open(name+'.json'));ix=np.array(rec['kept']);x=np.array(list(itertools.product(np.arange(9)+.5,repeat=2)));y,a,u=fields(x,ds,43.5);z,e=embedded(x,y,a)
 if len(ix)!=75 or len(set(ix))!=75 or abs(theta_metric(a[ix]).sum()-rec['slice_budget'])>1e-8:raise ValueError(name)
 for key,p0 in [('no_slip',x),('dipole',z)]:
  ar=rec['arms'][key];q=np.c_[p0[ix],a[ix]];locked=sum(t[2]>0 for t in locks(x[ix],q,8.98))
  if locked!=(0 if key=='dipole' else 6):raise ValueError(locked)
  nm=name+'_'+key;p=np.loadtxt(nm+'_free.csv',delimiter=',');ck=checks(p);v=max(float(s['side']) for s in ck.values() if s['reason']=='ok')
  if len(p)!=75 or len([u for u in ck.values() if u['reason']=='ok'])!=3 or abs(v-ar['released']['side'])>1e-10:raise ValueError(nm)
  zsub=json.load(open(nm+'_subset.json'));sub=np.loadtxt(nm+'_subset.csv',delimiter=',');ss=checks(sub)
  if len(sub)!=zsub['incumbent'] or not all(t['reason']=='ok' and abs(float(t['side'])-float(zsub['v20'][k]['side']))<5e-12 and float(t['side'])<8.98 for k,t in ss.items()):raise ValueError(nm)
  print(nm,'intact',round(v,9),'target-box count',len(sub),'original locks before/after',locked,sum(t[2]>0 for t in locks(x[ix],p,8.98)))
g=json.load(open('gate.json'));ck=checks(np.loadtxt('control.csv',delimiter=','))
if not np.allclose(g['dipole_windings'],[1,-1,0]) or not all(v['reason']=='ok' and float(v['side'])<2.72 for v in ck.values()):raise ValueError('gate')
print('five-tile control',ck['decimal']['side'])
