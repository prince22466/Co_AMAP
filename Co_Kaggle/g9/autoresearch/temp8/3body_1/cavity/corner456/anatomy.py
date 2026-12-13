from check import *
def culprit(q,L,md,z):
 i,j=cKDTree(q[:,:2]).query_pairs(1.43,output_type='ndarray').T;fr=np.array([0,P/4,P/2,3*P/4]) if md else np.array([0,P/2]);t=np.c_[q[i,2,None]+fr,q[j,2,None]+fr];d=q[i,:2]-q[j,:2];x=abs(d[:,0,None]*np.cos(t)+d[:,1,None]*np.sin(t));a=t-q[i,2,None];b=t-q[j,2,None];hh=half(a)+half(b);rr=relief(a,md)+relief(b,md)
 def need(g,r):return np.where(g<=0,0,np.where(r>1e-12,g/np.maximum(r,1e-30),np.inf))
 T=need(hh-x,rr).min(1);W=need(abs(q[:,:2])+half(q[:,2,None])-L/2,relief(q[:,2,None],md));s=int(np.argmax(T));u,v=np.unravel_index(W.argmax(),W.shape)
 return dict(critical_pair=[int(i[s]),int(j[s])],pair_min_level=float(T[s]),critical_wall_tile=int(u),wall_axis=int(v),wall_min_level=float(W[u,v]),actual_required_level=float(max(T.max(),W.max())),lp_level=float(z),actual_true_violating_pairs=int((T>1e-9).sum()),actual_true_violating_walls=int((W>1e-9).sum()),below_returned_guard=bool(max(T.max(),W.max())<z+1e-8))
def main(src,out):
 z=json.loads((out/'plan.json').read_text());L=z['strict_target'];inc=DD(z['original']['decimal']['side']);s=source(src)[0];rr=[];an=[];p={'source':s}
 for md in (0,1):
  a=json.loads((out/f'arm_{md}.json').read_text());f=json.loads((out/f'finish_{md}.json').read_text());p[str(md)]=read(out/f"final_{md}_{f['best'][1]}.csv",[456])[456];base=read(out/f"final_{md}_{f['best'][1]}.csv",[456])[456]
  for r in a['rows']:
   ix=r['i'];q=np.load(out/f'proxy_{md}_{ix}.npz');v=culprit(q['restored'],L,md,q['level']);assert v['below_returned_guard'];an.append(dict(arm=md,i=ix,**v))
 for label,q in p.items():
  b=(group(src,456) if label=='source' else (out/f"final_{label}_{json.loads((out/f'finish_{label}.json').read_text())['best'][1]}.csv").read_bytes());ck=verify(b,456);ref=max(DD(t['side']) for t in ck.values());before=ref;h=hard(q,float(inc)+.01,.22)
  if h:
   cb=serialize(h[1]);v=verify(cb,456)
   if all(t['reason']=='ok' for t in v.values()):
    side=max(DD(t['side']) for t in v.values())
    if side<ref:ref=side;b=cb;ck=v
  name=f'neutral_{label}.csv';(out/name).write_bytes(b);rr.append(dict(arm=label,before=str(before),file=name,v20=ck,vs_exact=str(DD(ck['decimal']['side'])-inc),material_offer=bool(ref<inc-DD('1e-9')),sha=hashlib.sha256(b).hexdigest()))
 (out/'anatomy.json').write_text(json.dumps(dict(fixed_pose_obstructions=an,matched_frozen_angle_true_square_precision=rr),indent=2));print([(x['arm'],x['vs_exact'],x['material_offer']) for x in rr])
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
