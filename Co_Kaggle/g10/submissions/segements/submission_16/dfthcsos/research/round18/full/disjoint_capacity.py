"""Endpoint matching bound for the fixed FeMoCo five-column offset lane."""
import argparse
import itertools
import json
from pathlib import Path

def maximum(edges):
    for k in range(len(edges), -1, -1):
        for chosen in itertools.combinations(edges,k):
            if len({v for pair in chosen for v in pair})==2*k:
                return k,[list(x) for x in chosen]

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("checkpoint",type=Path)
    a.add_argument("--columns",type=int,default=75)
    q=a.parse_args()
    raw=q.checkpoint.read_text()
    try:
        p=json.loads(raw)
    except json.JSONDecodeError:
        p=json.loads(raw.splitlines()[-1])
    blocked={v for a in p["full"]+p["retained_partial"] for v in a[:2]}
    edges=[(i,i+5) for i in range(q.columns-5) if i not in blocked and i+5 not in blocked]
    k,w=maximum(edges)
    rows=[]
    for e in edges:
        sub=[v for v in edges if not set(v).intersection(e)]
        r,_=maximum(sub)
        rows.append(dict(pair=e,remaining_after_choice=r,total_capacity_with_choice=1+r))
    print(json.dumps(dict(candidate_edges=edges,max_remaining=k,matching_witness=w,branches=rows),indent=2))

if __name__=="__main__":
    main()
