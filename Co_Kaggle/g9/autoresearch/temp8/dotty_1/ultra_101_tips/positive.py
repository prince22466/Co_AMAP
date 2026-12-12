"""Map the existing exact owned packing through every relaxed constraint."""
from pathlib import Path
import json
import argparse
import numpy as np
from . import tips
from autoresearch.common.geometry import groups
from ..ultra_318.strike import verts

def main():
    p=argparse.ArgumentParser();p.add_argument('--reproduce-presolve-defect',action='store_true');p.add_argument('--matrix',type=Path);args=p.parse_args()
    tips.L=10.535536;tips.M=tips.L/2;tips.C0=tips.IJ@tips.old.axes(tips.TH)+tips.M
    P=np.array(dict(groups(Path('submission_13.csv')))[101],float);W=verts(P).reshape(-1,2)
    P[:,:2]+=tips.M-.5*(W.max(axis=0)+W.min(axis=0))
    U=P[abs(P[:,2])<1.e-6]
    rows=[]
    for mask in ((0,0,1,1),(0,0,3,3),(0,3,0,3),(3,3,3,3)):
        r,t=tips.parts(mask);Z=np.c_[tips.C0[t],np.full(sum(t),np.pi/4)]
        a=tips.geometric_model(r,t,[0.,0.],[0.,0.],plant=(Z,U),save_plant=args.matrix if mask==(0,0,3,3) else None)
        assert a['state']=='explicit_integer_plant_verified',a
        if args.reproduce_presolve_defect:
            q=tips.geometric_model(r,t,[0.,0.],[0.,0.],plant=(Z,U),presolve=True)
            a['default_highs_status']=q['state']
        rows.append(dict(mask=mask,**a))
    print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
