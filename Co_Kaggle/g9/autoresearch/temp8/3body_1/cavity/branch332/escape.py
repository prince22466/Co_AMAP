from selection import *
import gzip
def go(src,out):
 z=json.loads((out/'selection.json').read_text());certs=json.loads(gzip.decompress((out/'trees.json.gz').read_bytes()));cuts=[edges(r) for r in certs];known=set(cuts);p=read(src,[332])[332];M=build(p,.32);q,spec=M[:2];nm={(i,j):(x,y) for i,j,x,y,f in spec if j>=0};price={e:cost(q,*e,nm[e]) for e in nm};T=F('18.739305512003614');strong=lambda r:F(r['exact_lower_fraction'])>T
 def ask(b):
  r=optimize(M,set(b));ee=edges(r);assert not(set(b)&ee)
  if strong(r) and ee not in known:certs.append(r);cuts.append(ee);known.add(ee)
  return r
 lower=optset(cuts,price); candidates=[];rg=np.random.default_rng(15233321)
 for mode in range(3):
  S0=list(lower);d=[]
  for k in range(25):
   r=ask(S0);d.append(r['exact_lower'])
   if not strong(r):break
   ee=edges(r)
   def score(e):
    mid=lambda uv:(q[uv[0],:2]+q[uv[1],:2])/2
    distance=min(np.linalg.norm(mid(e)-mid(t)) for t in S0)
    # Modes cluster a local cut, favor high dual mass, or partition by distance to center of initial cut.
    weight=sum(x[0] for x in r['rows'] if tuple(x[1:3])==e)/S
    return (distance if mode==0 else .30*distance) +(.2 if mode!=2 else 1.5)*price[e][0][0]-(4. if mode else .5)*weight+.03*rg.random()
   S0.append(min(sorted(ee),key=score))
  if not strong(r):
   for e in list(reversed(S0)):
    if e in S0:
     ss=[v for v in S0 if v!=e];r1=ask(ss)
     if not strong(r1):S0=ss;r=r1
   candidates.append((len(S0),sum(price[e][0][0] for e in S0),S0,r['exact_lower']))
  print('strategy',mode,'cut',len(S0),'lower',r['exact_lower'],'trees',len(cuts),flush=True)
 if candidates:
  _,_,sel,best=min(candidates)
 else:sel=optset(cuts,price);best=ask(sel)['exact_lower']
 selected=[dict(edge=e,old=nm[e],alternatives=price[e][:3]) for e in sel];exclude=set().union(*cuts);decoy=[]
 for e in sel:
  cand=[f for f in nm if f not in exclude and f not in decoy]
  def score(x):
   t,y=price[e][0],price[x][0];degt=lambda ed:sum(abs((q[i,2]+np.pi/4)%(np.pi/2)-np.pi/4)>.1 for i in ed)
   return 4*abs(t[0]-y[0])+.2*abs(t[1]-y[1])/15+abs(np.linalg.norm(q[e[0],:2]-q[e[1],:2])-np.linalg.norm(q[x[0],:2]-q[x[1],:2]))+.35*abs(degt(e)-degt(x))+.03*rg.random()
  decoy.append(min(cand,key=score))
 z.update(before_further_cuts=z['distinct_verified_trees'],distinct_verified_trees=len(cuts),escape=best<float(T),selected=selected,decoy=[dict(edge=e,old=nm[e],alternatives=price[e][:3]) for e in decoy],oracle_lower_after=best,hitting_lower_bound=len(optset(cuts,price)),inclusion_minimal=bool(candidates))
 (out/'trees.json.gz').write_bytes(gzip.compress(json.dumps(certs).encode(),mtime=0));(out/'selection.json').write_text(json.dumps(z,indent=2));print('FINAL',len(cuts),sel,best,z['hitting_lower_bound'],flush=True)
if __name__=='__main__':go(*map(Path,sys.argv[1:3]))
