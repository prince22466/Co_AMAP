from slp import *
import time,math
S1=[.012,.003,.001,.0003,.00008,.00002];S2=[.02,.007,.002,.0006,.00015,.00004,.00001]
def held(q,s):
 w=fixed(q,s,.65)
 if w is None:w=fixed(q,s,1.8)
 return w
def trial(start,j,field,H,gate,mode,lb,small):
 n=len(j);sym=Sym(start,j,mode==1);free=Sym(start,j,False);cap=(130,210) if small else (330,460)
 p,n1=nonlinear(start,sym,H,cap[0],0,lb,bias=field)
 w=held(p,sym);init=held(start,sym)
 if w is None or (init is not None and length(init)<length(w)):w=init
 if w is None:return None,None,None
 w,t1=rounds(w,sym,S1)
 s1,b1,v1=exact(w);r=dict(phase1=None if s1 is None else str(s1),phase1_v20=v1,stage1_evals=n1,phase1_slp=t1,phase1_odd_rms=float(np.mean(symmetry_delta(w,j)**2)**.5),gate=gate)
 if s1 is None or float(s1)>gate:r['released']=False;return r,w,None
 # Equal prescribed release for BOTH arms, selected independently of the indicator.
 # Project to the opposite representation of the mirror action (M-odd displacement).
 r['released']=True;w0=w.copy();best=(s1,w.copy(),v1)
 tries=[]
 for a in [-1,1]:
  seed=w+a*field;u,k=nonlinear(seed,free,H,cap[1],1,lb);ww=held(u,free)
  if ww is None:tries.append(None);continue
  ww,t2=rounds(ww,free,S2);ss,bb,v=exact(ww);tries.append(dict(sign=a,evals=k,slp=t2,legal_side=str(ss) if ss else None,symmetry_odd_rms=float(np.mean(symmetry_delta(ww,j)**2)**.5)))
  if ss is not None and ss<best[0]:best=(ss,ww.copy(),v)
 r.update(final_side=str(best[0]),finally_better_than_phase1=float(s1-best[0]),final_odd_rms=float(np.mean(symmetry_delta(best[1],j)**2)**.5),release_tries=tries,final_v20=best[2])
 return r,w0,best[1]
def fixture(h,out):
 lib=kernel(out);attempts=[]
 for sd in range(75):
  rng=np.random.default_rng(5500+sd);NF=3+sd%3;npair=2+sd%2;n=NF+npair*2;j=np.r_[np.arange(NF),NF+np.arange(npair,2*npair),NF+np.arange(npair)];z=np.zeros((n,3));z[:NF,0]=z[:NF,1]=np.linspace(-1.28,1.28,NF);z[:NF,2]=rng.choice([0.,P/4],NF);z[NF:NF+npair,:2]=rng.uniform(-1.45,1.45,(npair,2));z[NF:NF+npair,2]=rng.uniform(-.6,.6,npair);z[NF+npair:]=z[NF:NF+npair][:,[1,0,2]];z[NF+npair:,2]*=-1
  field=symmetry_delta(rng.normal(0,.35,(n,3)),j);qs=[];rs=[];H=math.sqrt(n)*1.02;gate=math.sqrt(n)+2.4
  for m in (0,1):
   r,w,q=trial(z,j,field,H,gate,m,lib,True);rs.append(r);qs.append((w,q))
  if any(t is None or not t.get('released') for t in rs):continue
  win=float(rs[0]['final_side'])-float(rs[1]['final_side']);attempts.append([sd,win,rs[1]['finally_better_than_phase1']])
  if win>.002 and rs[1]['finally_better_than_phase1']>.002 and rs[1]['final_odd_rms']>.001:
   for m,(w,q) in enumerate(qs):(out/f'fixture_phase_{m}.csv').write_bytes(serialize(w));(out/f'fixture_final_{m}.csv').write_bytes(serialize(q))
   rec=dict(seed=sd,initial=z.tolist(),reflection_permutation=j.tolist(),field=field.tolist(),target=H,gate=gate,matching='identical initial, bias, L-BFGS caps, signed release tape and LP counts; difference is timing of full degrees of freedom',arms=rs,screened=attempts)
   (out/'fixture.json').write_text(json.dumps(rec,indent=2));print('fixture',sd,win,flush=True);return
 raise AssertionError('no positive mechanism control')
def real(src,out,m):
 lib=kernel(out);p,j,s,q=prepared(src);base=fixed(q,s);L=length(p);start0,bb,ck=exact(base);assert start0 is not None
 z=json.loads((out/'plan.json').read_text());rr=[];best=None
 for i in range(4):
  rng=np.random.default_rng(93770+i);raw=rng.normal(size=base.shape);bias=symmetry_delta(raw,j);hot=(abs(np.sin(2*base[:,2]))>.08);scale=[.035,.13,.21,.08][i];bias*=scale*np.where(hot,1.,.28)[:,None];bias[:,2]*=.48
  warm=np.zeros_like(base)
  if i:
   warm=s.proj(base+raw*np.array([.025,.025,.013])*hot[:,None]*(i/2))-base
  zz=base+warm;start=hashlib.sha256(serialize(zz)).hexdigest();r,w,fin=trial(zz,j,bias,L-.001,L+.005,m,lib,False)
  if r is not None:r.update(i=i,shared_start_sha=start)
  if fin is not None:
   sc=DD(r['final_side']);(out/f'phase_{m}_{i}.csv').write_bytes(serialize(w));(out/f'final_{m}_{i}.csv').write_bytes(serialize(fin))
   if best is None or sc<best[0]:best=(sc,i)
  rr.append(r);(out/f'arm_{m}.json').write_text(json.dumps(dict(best=None if best is None else [str(best[0]),best[1]],rows=rr),indent=2));print(i,None if best is None else str(best[0]),flush=True)
def prep(src,out):
 p,j,s,q=prepared(src);base=fixed(q,s);b,sb,v=exact(base);inc=verify(group(src,377),377);r=dict(n=377,selection='near mirror, finite exact involution, material scalar gap and already near-legal quotient',matching=match(p,3)[1:],reps=int(s.M.shape[1]),full_dofs=int(3*len(p)),source_v20=inc,projected_legal_v20=v,source_group_sha=hashlib.sha256(group(src,377)).hexdigest(),gate=length(p)+.005,opposite_release_budget_per_tape=2,planned_tapes=4,reflection=j.tolist())
 (out/'plan.json').write_text(json.dumps(r,indent=2));(out/'legal_quotient.csv').write_bytes(sb);fixture(src,out)
if __name__=='__main__':
 src,out=map(Path,sys.argv[1:3])
 if sys.argv[3]=='prep':prep(src,out)
 else:real(src,out,int(sys.argv[3]))
