"""Global fixed-bearing, fixed-separation-branch LP polish, then pinned v20 check on certified result. No target coordinates."""
import math, json, glob, os, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from autoresearch.common.score_official import verify
def polish(p):
    n=len(p);m=2*n+1;obj=np.zeros(m);obj[-1]=1;A=[];B=[];w=.5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))
    z=1e-8
    for i in range(n):
        for j in range(i):
            angles=[p[i,2],p[i,2]+np.pi/2,p[j,2],p[j,2]+np.pi/2];AX=np.stack((np.cos(angles),np.sin(angles)),axis=1);proj=AX@(p[i,:2]-p[j,:2]);k=np.argmax(abs(proj));a=AX[k]*np.sign(proj[k]);r=np.zeros(m);r[2*i:2*i+2]=-a;r[2*j:2*j+2]=a;A.append(r);B.append(-(.5*(1+abs(math.cos(angles[0]-angles[2]))+abs(math.sin(angles[0]-angles[2])))+z))
        for j in range(2):
            r=np.zeros(m);r[2*i+j]=1;r[-1]=-1;A.append(r);B.append(-w[i]-z)
    res=linprog(obj,A_ub=A,b_ub=B,bounds=[(width+z,None) for width in np.repeat(w,2)]+[(0,None)],method="highs",options={"primal_feasibility_tolerance":1e-9})
    if not res.success: return None,None
    q=np.column_stack((res.x[:-1].reshape(-1,2),p[:,2])); rows=[tuple(map(lambda s:repr(float(s)),row)) for row in q];v=verify((n,rows));return (float(v[2]) if v[2] is not None else None),rows
def main():
    report={}
    for filename in sys.argv[1:]:
        f=Path(filename); a=[]
        for line in f.read_text().splitlines():
            if not line: continue
            id,s0,*_=line.split()
            p=np.loadtxt(f.with_name(f.stem+'_'+str(id)+'.txt'))
            side,rows=polish(p);a.append({'seed':int(id),'uniform':float(s0),'polished':side})
        gate=2.708 if len(p)==5 else 3.708
        ok=[x for x in a if x['polished'] is not None];record={'n':len(p),'num_starts':len(a),'target':gate,'valid':len(ok),'wins':sum(x['polished']<gate for x in ok),'best':min(ok,key=lambda x:x['polished']) if ok else None,'runs':a}
        report[str(f)]=record
        print(f, {k:v for k,v in record.items() if k!='runs'})
    Path('dotty_1/ultra_transfer/receipt.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
