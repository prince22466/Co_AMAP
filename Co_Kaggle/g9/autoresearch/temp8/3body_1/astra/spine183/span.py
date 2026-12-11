import spine as sp
import itertools,math,json,collections,numpy as np
from pathlib import Path
rows=[];counts=collections.Counter();cuts=collections.defaultdict(list);refine=0;subbins=0
for K,l,r,a in itertools.product([14,15,16],range(3),range(3),[math.atan2(5,12),math.atan2(3,4)]):
 sums=collections.Counter()
 for i in range(64):
  sp.RANGE=(.025,.0075);sp.SHIFT=(0,0);y=(57+2*i)/40;z=sp.test(13.99,K,l,r,y,a,True,False)
  if z is None or z[0] is None:continue
  cap=int(169+K-z[0]);
  if cap>=183:
   refine+=1;res=[];sp.RANGE=(.00625,.00375)
   for hs,sl,sr in itertools.product([-.01875,-.00625,.00625,.01875],[-.00375,.00375],[-.00375,.00375]):
    sp.SHIFT=(sl,sr);z=sp.test(13.99,K,l,r,y+hs,a,True,False);subbins+=1
    if z is not None and z[0] is not None:res.append(int(169+K-z[0]))
   if not res:continue
   cap=min(cap,max(res))
  sums[cap]+=1;cuts[K].append(cap)
 counts.update(sums);rows.append([K,l,r,a,dict(sums)])
print(dict(counts),{k:max(v) for k,v in cuts.items()});Path('span.json').write_text(json.dumps({'columns':rows,'hist':sorted(counts.items()),'per_K':{k:max(v) for k,v in cuts.items()},'refined':refine,'child_cells':subbins},indent=1)+'\n')
