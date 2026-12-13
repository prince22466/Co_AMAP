from make import *
m=13;L=F(135699,10000);base=banks(m,L,2,0,3);optional=[];ph=F(3,10);sh=F(4,21)
for i in range(m-2):
 j=m-3-i;x=F(1,2)+i;y=F(1,2)+j;optional.extend([(L-x,y),(x,L-y)])
def local(k):
 c=k+ph;return [a for a,p in enumerate(optional) if abs(c-uv(*p)[0])<R+sh]
if __name__=='__main__':
 if len(sys.argv)>1:
  inds=list(map(int,sys.argv[1:]));out=[]
  for mask in inds:
   A=sorted(set(base+[p for i,p in enumerate(optional) if mask>>i&1]));
   for key,d in [('rigid',F(0)),('free',sh)]:
    a,t,r=clipping(m,L,2,0,3,ph,d,override=A);emit(f'word{mask}_{key}.csv',a,t);out.append(dict(mask=mask,key=key,**r));print(out[-1])
  Path('bestwords.json').write_text(json.dumps(out,indent=2)+'\n')
 else:
  low,high=map(F,os.environ.get('SUPPORT_SPAN',str(L)+':'+str(L)).split(':'))
  def pos(z,ll):return tuple(t+(ll-L if (2*t).denominator!=1 else F(0)) for t in z)
  def permanent(a,b):return all(max(abs(u-v) for u,v in zip(pos(a,ll),pos(b,ll)))<1 for ll in (low,high))
  bans=[1<<i for i,t in enumerate(optional) if any(permanent(t,q) for q in base)]
  bans +=[(1<<i)|(1<<j) for i,t in enumerate(optional) for j,q in enumerate(optional[:i]) if permanent(t,q)]
  Path('ban.txt').write_text(' '.join(map(str,bans))+'\n');
  with open('local.txt','w') as f:
   f.write(f'{len(base)} {len(optional)}\n');
   for k in range(-1,int((C+S)*L)+2):
    ids=local(k);f.write(' '.join(map(str,[k,len(ids),*ids]))+'\n');vals=[]
    # Only obstacles inside this projection neighborhood can affect any allowed v.
    locbase=[p for p in base if abs(k+ph-uv(*p)[0])<R+sh]
    for mask in range(1<<len(ids)):
     aa=locbase+[optional[i] for j,i in enumerate(ids) if mask>>j&1];vals.append(len(mkstates(k,ph,sh,aa,L)[0]));
    f.write(' '.join(map(str,vals))+'\n');print(k,len(ids),flush=True)
