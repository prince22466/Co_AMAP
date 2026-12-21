"""Recompute a fixed-dictionary weight control without rerunning matched fits."""
import argparse,json
from pathlib import Path
from compact_lookup_frontier import case
from quantized_pursuit import read_target
from early_templates import constraint_table, late_controls, nearest_builder

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("s14",type=Path);a.add_argument("seed",type=Path);a.add_argument("out",type=Path)
    p=a.parse_args()
    t,pair,edges=read_target(p.s14)
    shape,bits,_,g,_,seed_met=case(p.seed)
    result={}
    for mask,rank in ((0,0),(3,0),(7,0),(7,2),(15,2)):
        lock=tuple(i for i in range(bits-1) if mask>>i&1)
        fullmask=mask|((1<<(bits-1)) if bits-2 in lock else 0)
        table=constraint_table(g,bits,lock,rank)
        project=nearest_builder(table,bits,fullmask)
        value=late_controls(p.seed,g,project,edges,bits,pair.n,t,pair,shape,seed_met)
        result[f"m{mask}-k{rank}"]=value
        p.out.write_text(json.dumps(result,indent=2)+"\n")
        print(mask,rank,value,flush=True)
