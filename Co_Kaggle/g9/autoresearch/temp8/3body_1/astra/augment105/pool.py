"""Reconstruct the unchanged 4,048 registrations, but never read n105 geometry."""
import sys,json,hashlib,inspect,gzip
from pathlib import Path
src=Path(sys.argv[1]);gof=Path(sys.argv[2]).resolve();base=gof.parents[2]
sys.path[:0]=[str(gof.parent),str(base/'seam'),str(base/'research_astra_solver'),str(base/'research_astra_solver'/'compact'),str(base/'local_replay')]
import go
# Preserve the original registration/stratification implementation; narrow input set and replace the old target scalar I/O.
s=inspect.getsource(go.register).split(' cmap={}',1)[0].replace('def register(src,out):','def unchanged(src,out):').replace('read(src,range(76,199))','read(src,set(range(76,199))-{105})').replace("inc=DD(verify(group(src,105),105)['decimal']['side'])","inc=DD('10.789303783742995')")
assert 'group(src,105)'not in s and 'range(76,199))-{105}' in s
s+='\n return host,A,retained,dict(foreign_donors=donors,foreign_anchor_pairs=allpairs,raw_matching_motifs=rawmotifs,dedup_templates=len(reg),balanced_templates=len(retained))\n'
exec(s,go.__dict__)
host,A,R,stats=go.unchanged(src,Path('.'));entries={};register=[];H=[]
def pose(v):return tuple(format(float(z),'.17g')for z in v)
for h in host:H.append(pose(h))
for n,a,b,inds,pat,v,area,hit in R:
 for ha in hit:
  aa,ab,M,w=A[ha];q=go.geom(pat,M.T,go.np.zeros(2));q[:,:2]+=host[aa,:2];q[:,:2]+=(w-v)@M.T/2;regid=len(register);register.append([int(n),int(a),int(b),int(aa),int(ab),list(map(int,inds))])
  for ti,di in enumerate(q):entries.setdefault(pose(di),[]).append([regid,int(inds[ti])])
stats['registered_cases']=len(register);stats['pose_appearances']=sum(len(s0)for s0 in entries.values());stats['distinct_exact_triples']=len(entries)
d=dict(host=H,candidates=[[*p,orig]for p,orig in entries.items()],registrations=register,old_code_SHA=hashlib.sha256(gof.read_bytes()).hexdigest(),hosts=104,excluded_105_on_input=True,stats=stats)
with gzip.GzipFile('pool.json.gz','wb',mtime=0)as f:f.write(json.dumps(d,separators=(',',':')).encode())
print(stats)
