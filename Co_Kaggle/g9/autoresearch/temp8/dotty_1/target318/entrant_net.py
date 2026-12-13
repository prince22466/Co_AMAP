"""Bound single entrant width around fixed or small-moved S13 307/308 donors."""
import argparse, csv, hashlib, json, math, subprocess
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.target318.seam_growth import GOAL, DONORS, seam_contacts
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import center
HERE=Path(__file__).parent
M=288
K=48
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('out',type=Path);z=a.parse_args()
    o=z.out.resolve();o.mkdir(parents=True,exist_ok=True)
    exe=o/'entrant_net'
    subprocess.run(['g++','-O3','-std=c++17',str(HERE/'entrant_net.cpp'),'-o',str(exe)],check=True)
    R=[]
    for n,raw in groups(z.baseline):
        if n>max(DONORS):break
        if n not in DONORS:continue
        p,_=center(np.asarray(raw,float));p[:,:2]+=.5*GOAL
        source=o/f'donor_{n}_xytheta.txt';seam=o/f'seam_{n}_xy.txt'
        np.savetxt(source,p,fmt='%.17g')
        _,m,u=seam_contacts(p)
        np.savetxt(seam,m,fmt='%.17g')
        for d,eps in ((0.,0.),(.014,.012),(.030,.022)):
            # An inset fixed square stays in any tile moved by at most d in
            # each coordinate and rotated by eps: (1-inset)*(1+eps)+2sqrt(2)d<=1.
            inset=1.-(1.-2*math.sqrt(2)*d)/(1.+eps)
            r=subprocess.run([str(exe),format(GOAL,'.17g'),str(M),str(K),format(inset,'.17g'),str(source),str(seam)],check=True,stdout=subprocess.PIPE,text=True)
            L,x,y,a,sc,up,c1,c2,total=r.stdout.split()
            R.append(dict(n=n,motion_coord=d,motion_angle=eps,donor_inset=inset,peak_sample_width=float(L),
                          p=[float(x),float(y),float(a)],peak_near_sampled_seam=float(sc),
                          guarded_width_bound_on_unit_or_smaller_entrant=float(up),points_above_half=int(c1),points_above_quarter=int(c2),sampled_centers=int(total)))
            print(n,d,eps,L,sc,up,flush=True)
    U=dict(grid=M,bearings=K,box=GOAL,scope='one entrant with frozen insets centered at original donor offsets; not arbitrary or multi-tile topology',
           baseline_sha256=hashlib.sha256(z.baseline.read_bytes()).hexdigest(),runs=R)
    (o/'receipt.json').write_text(json.dumps(U,indent=2)+'\n')
if __name__=='__main__':main()
