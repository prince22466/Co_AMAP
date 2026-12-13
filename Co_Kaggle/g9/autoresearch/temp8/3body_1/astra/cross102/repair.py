from cross import *
from staged import repair,insertion_candidates,axes_gap,recenter_full
from refit import refit
rs=[]
for f in ['collar0.csv','collar1.csv']:
 p=np.loadtxt(f,delimiter=',',skiprows=1);s=np.ones(len(p));points,gap=insertion_candidates(p,s,L,.70,np.random.default_rng(16),[0,math.pi/4,math.atan(.5),-math.atan(.5)]);p=np.vstack([p,points[np.argmax(gap)]]);s=np.r_[s,.70]
 for scale in [.70,.85,1.]:
  s[-1]=scale;p=repair(p,s,L,110,.16)
 near=cKDTree(p[:,:2]).query_pairs(1.415,output_type='ndarray');g=axes_gap(p[near[:,0]],p[near[:,1]],s[near[:,0]],s[near[:,1]])
 lp=refit(p,L,.18);c=None
 if lp is not None:
  c=checks(lp[1])
  if all(v['reason']=='ok' and float(v['side'])<10.60582 for v in c.values()):np.savetxt('candidate102.csv',lp[1],delimiter=',',header='x,y,angle',comments='',fmt='%.16g')
 rs.append(dict(f=f,best_initial_70pct_gap=float(gap.max()),final_max_overlap=max(0,-float(g.min())),final_max_wall=recenter_full(p,L),hard_LP=None if lp is None else lp[0],verified=c))
pathlib.Path('repair.json').write_text(json.dumps(rs,indent=2)+'\n');print(rs)
