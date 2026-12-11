"""Dense fanning rows: solve mixed occupancy with independently displaced normals and variable local bearing."""
from engine import *
from scipy.sparse.csgraph import maximum_bipartite_matching
L=10.98
def bankfan(B,base,sigma,flex):
 r=[];
 for j in range(-12,13):
  opts=[];meta=[]
  # Cartesian state set lives on each row independently. Easing a crowded end no longer shifts every row of its bank.
  vars=[(0.,0.)]+([(-.18,0.),(.18,0.),(-.1,-3.),(.1,3.),(-.1,3.),(.1,-3.)] if flex else [])
  if flex=='deep':vars=[(0.,0.),(-.44,0.),(.44,0.),(-.31,-7.),(.31,7.),(-.31,7.),(.31,-7.),(0.,-5.),(0.,5.)]
  for dl,alpha in vars:
   a=np.deg2rad(base);e=np.array([np.cos(a),np.sin(a)]);f=np.array([-np.sin(a),np.cos(a)])
   xy=np.full(2,L/2)+((j+sigma)*PITCH+dl)*f
   ang=np.deg2rad(base+alpha);u=np.array([np.cos(ang),np.sin(ang)]);h=half(ang)+EPS
   lo=-30.;hi=30.
   for d in (0,1):
    if abs(u[d])<1e-10:
     if xy[d]<h or xy[d]>L-h:lo=1;hi=-1;break
    else:
     m,M=sorted([(h-xy[d])/u[d],(L-h-xy[d])/u[d]]);lo=max(lo,m);hi=min(hi,M)
   if lo>hi:continue
   for ph in [0.,.48]:
    m=int(np.floor((hi-lo-ph)/PITCH))+1
    if m<=0:continue
    t=lo+ph+np.arange(m)*PITCH if not B else hi-ph-np.arange(m)*PITCH
    opts.append(np.c_[xy+t[:,None]*u,np.full(m,ang)]);meta.append([dl,alpha,ph])
  if opts:r.append((B,j,opts,meta))
 return r
def upper(rows):
 p=[];es=[];bankids=[[],[]]
 for b,j,opts,meta in rows:
  O=[];lmax=max(map(len,opts))
  for q in opts:O.append(np.arange(len(p),len(p)+len(q)));p.extend(q)
  es.append(O);bankids[b].append((len(es)-1,j,lmax))
 p=np.array(p);g=np.zeros((len(p),len(p)),bool);i,j=cKDTree(p[:,:2]).query_pairs(1.415,output_type='ndarray').T;bad=margin(p[i],p[j])< -1e-8;g[i[bad],j[bad]]=True;g|=g.T.copy()
 if len(p)==0:raise ValueError()
 G=[]
 for ra,ja,la in bankids[0]:
  blocks=[]
  for rb,jb,lb in bankids[1]:
   ok=np.zeros((la,lb),bool)
   for oa in es[ra]:
    for ob in es[rb]:
     hit=g[np.ix_(oa,ob)].cumsum(0).cumsum(1)>0;ok[:len(oa),:len(ob)]|=~hit
   blocks.append(~ok)
  G.append(np.hstack(blocks))
 G=np.vstack(G);mt=maximum_bipartite_matching(sparse.csr_matrix(G),perm_type='column');num=np.sum(mt>=0)
 return dict(upper=int(sum(G.shape)-num),slot_totals=list(G.shape),matched=int(num),match=[[i,int(v)] for i,v in enumerate(mt) if v>=0],num_poses=len(p))
def fixture(A,B):
 rows=[]
 for bank0,shift in [(0,A),(1,B)]:
  options=[]
  for d in ([0.,(-1 if not bank0 else 1)*.18] if shift else [0.]):
   for ph in [-.04,.04]:
    a=np.deg2rad(3*(1-2*bank0));v=np.c_[[-.5*PITCH,.5*PITCH],[0.,0.]]@rotate(a).T+[1.12+ph,.87+bank0*.84+d];options.append(np.c_[v,np.full(2,a)])
  rows.append((bank0,0,options))
 return rows
def calibration():
 out={}
 for a,b in itertools.product((0,1),repeat=2):
  r,p=solve(fixture(a,b),True,0);out[f'{a}{b}']=r;print('control',a,b,r['count'],flush=True)
  if a==b==1:np.savetxt('control.csv',p,delimiter=',',fmt='%.16g')
 if out['11']['count']!=4 or out['00']['count']>=4:raise ValueError(out)
 Path('gate.json').write_text(json.dumps(out,indent=2))
def real(label,angles,phase):
 result={}
 for mode,fl in [('fixed',False),('mobile',True)]:
  rows=bankfan(0,angles[0],phase[0],fl)+bankfan(1,angles[1],phase[1],fl);u=upper(rows);print(label,mode,'preflight',u['upper'],u['slot_totals'],flush=True)
  rr=[x[:3] for x in rows]
  # Search only a mobile profile passing preflight. Fixed arm is the direct comparison for that accepted mobile profile.
  if fl and u['upper']<115:z={'preflight_rejection':True};p=None
  else:z,p=solve(rr,True,16,6)
  z['preflight']=u
  if p is not None:
   m=[rows[[(row[0],row[1]) for row in rows].index((q['bank'],q['row']))][3][q['phase_index']] for q in z['row_choices']];z['mobile_chosen']=m
   np.savetxt(f'{label}_{mode}.csv',p,delimiter=',',fmt='%.16g')
  result[mode]=z;print(label,mode,'fit',z.get('count'),z.get('finite_bound'),flush=True)
 Path(label+'.json').write_text(json.dumps(result,indent=2))
cases2={'left15':((15.,-32.),(.35,.68)),'left8':((8.,-35.),(.27,.58))}
def deep():
 angles,phase=cases2['left15'];rows=bankfan(0,angles[0],phase[0],'deep')+bankfan(1,angles[1],phase[1],'deep');u=upper(rows);print('deep preflight',u['upper'],u['slot_totals'],flush=True)
 if u['upper']<115:z={'preflight_rejection':True};p=None
 else:z,p=solve([row[:3] for row in rows],True,16,12)
 if p is not None:
  allkeys=[(r[0],r[1]) for r in rows];z['mobile_chosen']=[rows[allkeys.index((v['bank'],v['row']))][3][v['phase_index']] for v in z['row_choices']];np.savetxt('deep.csv',p,delimiter=',',fmt='%.16g')
 z['preflight']=u;Path('deep.json').write_text(json.dumps(z,indent=2));print('deep',z.get('count'),z.get('finite_bound'),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='deep':deep()
 elif sys.argv[1]=='gate':calibration()
 else:real(sys.argv[1],*cases2[sys.argv[1]])
