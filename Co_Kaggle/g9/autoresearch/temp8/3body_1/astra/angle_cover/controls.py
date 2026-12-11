import os,sys,math,json,gzip
from run import tryq
from certificate import replay,F
import numpy as np
from refit import checks
out=[]
for theta,L in [(F(0),'3.00001'),(F(1,25),'3.38')]:
    a=2*math.atan(float(theta));c,s=math.cos(a),math.sin(a);p=[]
    for i in range(-1,2):
        for j in range(-1,2):
            x=i*(1+1e-7)+([.0,.049,-.026][j+1] if theta else 0);y=j*(1+1e-7)
            p.append([x*c-y*s+float(L)/2,x*s+y*c+float(L)/2,a])
    v=checks(np.asarray(p));assert all(z['side'] and float(z['side'])<=float(L) for z in v.values())
    r=min((tryq(L,theta,theta,q,ph,ph) for q in (1,2,3) for ph in (0,2)),key=lambda x:x['bound'])
    assert len(p)==r['bound']==replay(r)
    out.append(dict(L=L,t=str(theta),poses=p,bound=r['bound'],v20=v,certificate=r))
open('controls.json','w').write(json.dumps(out,indent=2)+'\n')
print([(r['bound'],r['v20']['decimal']['side']) for r in out])
