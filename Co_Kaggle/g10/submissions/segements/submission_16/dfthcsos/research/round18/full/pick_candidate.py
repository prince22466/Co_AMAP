"""Summarize bounded exact word-screen logs and select a strict score improvement."""
import argparse
import json
from pathlib import Path

def read(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("logs", nargs="+", type=Path)
    a.add_argument("--previous", type=float, default=1816550352.9351428)
    q=a.parse_args()
    res={}
    for path in q.logs:
        rows=read(path)
        assert rows[-1]["phase"] in ("best","reject"), path
        trials=[r for r in rows if r["phase"]=="trial"]
        passes=[r for r in trials if r.get("pass_word")]
        pool=next(r for r in rows if r["phase"]=="pool")
        best=rows[-1] if rows[-1]["phase"]=="best" else {}
        res[path.stem]=dict(mode=pool["mode"],pairs=len(pool["pairs"]),tested=len(trials),passed=len(passes),
                            min_e2=min((r["e2"] for r in trials),default=None),
                            min_pass=min(passes,key=lambda r:r["static_score"]) if passes else None,
                            improving_archive={k:best[k] for k in ("archive","sha256","static_score")} if best else None)
    passing=[(r["improving_archive"]["static_score"],name,r["improving_archive"])
             for name,r in res.items() if r["improving_archive"] and r["improving_archive"]["static_score"]<q.previous]
    print(json.dumps(dict(arms=res,selected=min(passing)[1:] if passing else None,
                          comparison=q.previous),indent=2))

if __name__=="__main__":
    main()
