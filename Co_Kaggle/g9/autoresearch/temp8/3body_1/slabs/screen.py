"""Look for better windows in deliberately oversized new tile donors."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
import math
import subprocess
import tempfile
import numpy as np
from closure import load,construct,side,relax_contacts
from pilot import half
from refit import checks

def rotate(p,theta):
    c,s=np.cos(theta),np.sin(theta)
    return np.c_[p[:,:2]@np.array([[c,s],[-s,c]]),p[:,2]+theta]

def window(scanner,layout,targets):
    h=half(layout[:,2])
    x,y=layout[:,:2].T
    boxes=np.c_[x-h,x+h,y-h,y+h]
    with tempfile.TemporaryFile(mode="w+") as stream:
        print(len(layout),len(targets),file=stream)
        np.savetxt(stream,boxes,fmt="%.17g")
        for (n,L) in targets:
            print(n,L,file=stream)
        stream.seek(0)
        result=subprocess.run([str(scanner.resolve())],stdin=stream,text=True,capture_output=True,check=True)
    records=[x.split() for x in result.stdout.splitlines()]
    assert len(records)==len(targets)
    return [(int(n),int(k),float(x),float(y)) for n,k,x,y in records],boxes

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("gaps",type=Path)
    parser.add_argument("scanner",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir()
    p=load(args.baseline)
    old={n:min(side(p[n]) if n in p else math.inf,1+math.isqrt(n-1)) for n in range(1,1001)}
    with args.gaps.open(newline="") as stream:
        q=[(int(r["n"]),float(r["reported_frontier_side"])) for r in csv.DictReader(stream)]
    sizes=sorted(q,key=lambda r:(old[r[0]]-r[1])/math.sqrt(r[0]),reverse=True)[:12]
    targets=[(n,old[n]-1e-7) for n,_ in sizes]
    donors=[]
    for n,r in sorted(p.items()):
        for scale in (2,3,4):
            count=n*scale*scale
            if count<=1000 or count>1900 or side(r)*scale>48: continue
            donors.append((n,scale,count,side(r)*scale/count**.5))
    donors.sort(key=lambda i:i[3])
    lead={}
    trials=0
    by={}
    for n,scale,count,_ in donors[:75]:
        q,_=construct(p[n],[("S",scale)])
        for theta in (0.,-.015,.015,-.040,.040,-.100,.100,np.pi/8):
            x=relax_contacts(rotate(q,theta))
            variants,boxes=window(args.scanner,x,targets)
            for (m,L),(idx,fit,kx,ky) in zip(targets,variants,strict=True):
                assert m==idx
                trials+=1
                row=dict(count=fit,donor=n,scale=scale,angle=theta)
                if m not in by or fit>by[m]["count"]:by[m]=row
                if fit<m:
                    continue
                chosen=(boxes[:,0]>=kx-1e-10)&(boxes[:,1]<=kx+L+1e-10)
                chosen&=(boxes[:,2]>=ky-1e-10)&(boxes[:,3]<=ky+L+1e-10)
                selected=x[chosen][:m]
                if len(selected)!=m:continue
                cert=checks(selected)
                if not all(c["side"] is not None and float(c["side"])<old[m] for c in cert.values()):continue
                worst=max(float(c["side"]) for c in cert.values())
                if m in lead and worst>=lead[m]["side"]:continue
                lead[m]=dict(side=worst,v20=cert,**row)
                with (args.out/f"offer_{m}.csv").open("w",newline="") as stream:
                    writer=csv.writer(stream)
                    writer.writerow(("id","n","square_id","x","y","angle"))
                    for i,p in enumerate(selected):
                        writer.writerow([m*(m-1)//2+i,m,i,*[format(u,".16g") for u in p]])
    (args.out/"receipt.json").write_text(json.dumps(dict(donors=min(75,len(donors)),tests=trials,best=by,offers=lead),indent=2)+"\n")

if __name__=="__main__":
    main()
