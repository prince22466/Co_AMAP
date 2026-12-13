"""No new packing: compare fixed pre-existing witnesses/subsets, retaining coordinate text."""
import subprocess,math,io,csv
from go import *
def windows(p,tg,bin):
 h=half(p[:,2]);v=np.c_[p[:,0]-h,p[:,0]+h,p[:,1]-h,p[:,1]+h]
 s=io.StringIO();s.write(f'{len(p)} {len(tg)}\n');np.savetxt(s,v,fmt='%.17g')
 for n,t in tg:s.write(f'{n} {t:.17g}\n')
 rr=subprocess.run([str(bin.resolve())],input=s.getvalue(),text=True,capture_output=True,check=True)
 return [tuple(float(y) for y in z.split()) for z in rr.stdout.splitlines()],v
def subrows(rows,n,v,x,y,T):
 sel=np.where((v[:,0]>=x-1e-11)&(v[:,1]<=x+T+1e-11)&(v[:,2]>=y-1e-11)&(v[:,3]<=y+T+1e-11))[0][:n]
 if len(sel)!=n:return None
 st=io.StringIO();writer=csv.DictWriter(st,fieldnames=rows[0].keys(),lineterminator='\n');writer.writeheader()
 for it,i in enumerate(sel):z=rows[i].copy();z.update(id=str(n*(n-1)//2+it),n=str(n),square_id=str(it));writer.writerow(z)
 return st.getvalue().encode()
def main(src,out,bin):
 z=json.loads((out/'result.json').read_text());obs=verify(group(src,369),369)
 # Do not open n55 poses or target description, even after its separate blind benchmark closed.
 data=read(src,[x for x in range(2,370) if x!=55]);B={i:min(math.ceil(math.sqrt(i)),length(data[i]) if i in data else 1e5) for i in range(2,370)};B[55]=7.9511939068
 assert abs(B[369]-float(obs['decimal']['side']))<1e-10
 R=[];offers=[];seen=set()
 for key in ['witness_0','witness_1','witness_2']:
  pp=out/(key+'.csv');b=pp.read_bytes();sha=hashlib.sha256(b).hexdigest()
  if sha in seen:continue
  seen.add(sha);rows=list(csv.DictReader(io.StringIO(b.decode())));p=np.array([[float(r[j]) for j in ('x','y','angle')] for r in rows]);ns=[n for n in range(2,len(rows)+1) if n==55 or B[n]>math.sqrt(n)+1e-13]
  r={}
  for label,margin in [('strict',-1e-10),('loose',3e-10)]:
   tg=[(n,B[n]+margin) for n in ns];hits,v=windows(p,tg,bin);potential=[]
   for (n,T),(k,cap,x,y) in zip(tg,hits):
    assert k==n
    if cap<n:continue
    bb=subrows(rows,n,v,x,y,T);assert bb is not None
    ck=verify(bb,n);side=obj(ck)
    if n==55:org=DD('7.9511939068')
    elif n in data:org=DD(verify(group(src,n),n)['decimal']['side'])
    else:org=DD(str(math.ceil(math.sqrt(n))))
    win=side is not None and side<org;potential.append([n,str(side),str(org),win])
    if win:offers.append([n,key,pp.name,label,str(side),str(org)]);(out/f'incidental_{n}.csv').write_bytes(bb)
   r[label]=potential
  R.append(dict(input=pp.name,group_hash=sha,sizes_tested=len(ns),**r))
 rec=dict(n369_s13=obs,submitted_source_comparison=[dict(arm=r['arm'],n=r['n'],delta_vs_S13_n369=str(DD(r['side'])-DD(obs['decimal']['side']))) for r in z['per_arm']],fixed_subset_screens=R,offers=offers,n55='never opened n55 reference; used already-known 7.9511939068 upper threshold',claim='No square coordinates were changed, moved, rotated or refitted. Two fixed-input numerical window screens, not a certificate for machine-scale gains.')
 (out/'comparisons.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec,indent=2))
if __name__=='__main__':main(*map(Path,sys.argv[1:4]))
