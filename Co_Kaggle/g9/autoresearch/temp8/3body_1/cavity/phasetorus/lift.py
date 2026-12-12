from synth import *
from transfer_patch import serialize,verify
from decimal import Decimal as DD
L=F(469,100);K=4
def poss(raw):
 c,s,x,y=des(raw);h=(abs(c)+abs(s))/2
 return [(x+i,y+j,c,s) for i,j in itertools.product(range(-1,6),repeat=2) if h<=x+i<=L-h and h<=y+j<=L-h]
def pairlegal(q,p):
 x,y,c,s=q;xx,yy,u,v=p;H=(1+abs(c*u+s*v)+abs(c*v-s*u))/2;return max(abs((x-xx)*X+(y-yy)*Y) for X,Y in [(c,s),(-s,c),(u,v),(-v,u)])>=H
def vertices(q,d):
 x,y,c,s=q;p=[(x+(a*c-b*s)/2,y+(a*s+b*c)/2) for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]]
 return p if d==0 else [(v,u) for u,v in p]
def chord(p,x):
 V=[]
 for a,b in zip(p,p[1:]+p[:1]):
  if min(a[0],b[0])<x<max(a[0],b[0]):
   t=(x-a[0])/(b[0]-a[0]);V.append(a[1]+t*(b[1]-a[1]))
 if len(V)==2:return min(V),max(V)
 if x in [a[0] for a in p]:return 'event'
 assert not V;return None
def capacity(q,d,phase,exact=False):
 n=math.floor(L-phase)+1;env=[];total=0
 for k in range(n):
  x=phase+k;rr=[chord(vertices(v,d),x) for v in q]
  if any(t=='event' for t in rr):return None,None
  occ=sorted(t for t in rr if t is not None);start=0;free=[]
  for a,b in occ:
   if a>start:free.append((start,a))
   start=max(start,b)
  if start<L:free.append((start,L))
  cnt=sum(math.floor(b-a+(0 if exact else 1e-8)) for a,b in free);total+=cnt;env.append(dict(line=str(x),free=[[str(a),str(b)] for a,b in free],cap=cnt))
 return total,env
def main(o):
 z=json.loads((o/'synth.json').read_text());phs=[F(3463,5000),F(9977,10000),F(21,25),F(3,4),F(19,20),F(9,10),F(4,5),F(37,50),F(43,50),F(49,50)]+[L-K+(1-(L-K))*F(2*i+1,60) for i in range(30)]
 out=[];tot=cc=blocked=0;surv=[];whist={};seen=set()
 for ni,S in enumerate(z['kept']):
  states=[]
  for p,t in itertools.product(*[poss(a) for a in S['tiles']]):
   key=(p,t);tot+=1
   if not pairlegal(*key):cc+=1;states.append(dict(i=[str(p[0]),str(p[1]),str(t[0]),str(t[1])],type='two_tilted_overlap'));continue
   ids=[str(p[0]),str(p[1]),str(t[0]),str(t[1])];hit=None;u=100
   for ph in phs:
    for d in [0,1]:
     v,env=capacity(key,d,ph,True)
     if v is not None:u=min(u,v)
     if v is not None and v<=14:hit=(d,str(ph),v,[x['cap'] for x in env]);break
    if hit:break
   if hit:blocked+=1;states.append(dict(i=ids,type='certified_fixed_lift_exclusion',cut=hit))
   else:surv.append(dict(pattern=ni,i=ids,best_axis_upper=u));states.append(dict(i=ids,type='not_excluded',upper=u))
   whist[u]=whist.get(u,0)+1
  out.append(dict(pattern=ni,tiles=S['tiles'],states=states))
  print(ni,len(states),'surv',len(surv),'elim',blocked,flush=True)
 f=dict(L=str(L),n=17,total_pattern_integer_lifts=tot,tilted_pair_overlaps=cc,fixed_legal_pairs_stabbing_excluded=blocked,unresolved=surv,upper_when_stopped=whist,patterns=out)
 (o/'lifts.json').write_text(json.dumps(f,separators=(',',':')));print('TOT',tot,cc,blocked,len(surv),whist)
 # Independent finite physical positive control: four upright corners and one central 45° unit.
 H=2.72;q=np.asarray([[a,b,0.]for a in [.5,H-.5] for b in [.5,H-.5]]+[[H/2,H/2,np.pi/4]]);bs=serialize(q);v=verify(bs,5);assert all(t['reason']=='ok' for t in v.values());(o/'positive_5.csv').write_bytes(bs);(o/'positive.json').write_text(json.dumps(dict(H=H,sha256=hashlib.sha256(bs).hexdigest(),v20=v),indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
