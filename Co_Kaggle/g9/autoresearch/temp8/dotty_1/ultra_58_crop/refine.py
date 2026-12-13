"""Close the earlier capped strict-width angle intervals, without a new grid scan."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from .crop import prep,reconstruct
from ..ultra_318.strike import verts,validate

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('run',type=Path);args=a.parse_args();out=args.run
    R=json.loads((out/'report.json').read_text());D=prep(out,1000)
    keys=sorted(row[0] for row in R['records'][0]['donors_unresolved'])
    src=out/'refine_poses.dat';dst=out/'refine_depth.dat';obj=out/'refine'
    with src.open('w') as f:
        print(len(keys),file=f)
        for k in keys:
            P=D[k];print(k,len(P),file=f);np.savetxt(f,P,fmt='%.17g')
    subprocess.run(['g++','-O3','-std=c++17',str(Path(__file__).with_name('refine.cpp')),'-o',str(obj)],check=True)
    with dst.open('w') as f:subprocess.run([str(obj),str(src)],stdout=f,check=True)
    rows=[]
    for line in dst.read_text().splitlines():
        p=line.split();rows.append([int(q) for q in p[:5]]+[float(q) for q in p[5:]])
    z=dict(tested=len(rows),closed=sum(r[2]==0 for r in rows),branches=sum(r[1] for r in rows),
           still_unresolved=[r for r in rows if r[2]>0],actual_largest=max(r[4] for r in rows))
    for k,node,no,up,actual,x,y,t in rows:
        if actual>=56:
            P=reconstruct(D[k],[k,len(D[k]),7.99995,0,actual,x,y,t],7.99995)
            z.setdefault('witnesses',[]).append(validate(out,P,actual,7.99995))
    (out/'refine.json').write_text(json.dumps(z,indent=2)+'\n')
    print(z,flush=True)

if __name__=='__main__':main()
