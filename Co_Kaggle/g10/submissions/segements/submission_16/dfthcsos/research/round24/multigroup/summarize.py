"""Condense recorded R24 experiments and exact circuit logs without changing metrics."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    data={}
    def read(rel):
        raw=(a.work/rel).read_bytes()
        return json.loads(raw),hashlib.sha256(raw).hexdigest()
    for arm in ("expanded","r50-adaptive","r30w60-b6","r30w60-b8","wide-joint","wide-curvature"):
        path=f"{arm}/receipt.json"
        if not (a.work/path).exists():continue
        d,h=read(path)
        d["complete_receipt_sha256"]=h
        for row in d.get("arms",{}).values():
            if "resource_prices" in row:
                prices=row.pop("resource_prices")
                row["stock_layouts_checked"]=len(prices)
                row["best_stock_layout"]=prices[0]
        data[arm]=d
    for name in ("r30-exact","r50-exact","wide-exact","wide-curvature-exact"):
        path=f"{name}/receipt.json"
        if not (a.work/path).exists():continue
        d,h=read(path)
        d["complete_receipt_sha256"]=h
        check=[line for line in (a.work/f"{name}.log").read_text().splitlines() if line.startswith("PASS:")]
        assert len(check)==1 and d["lookup_exact"]=="PASS",name
        d["exact_check_line"]=check[0]
        d["batches"]=[{k:row[k] for k in ("batch","quotient_T","new_T","Q")} for row in d["batches"]]
        data[name]=d
    for name in ("wide-witness","curvature-witness"):
        if (a.work/f"{name}.json").exists():
            d,h=read(f"{name}.json")
            d["complete_receipt_sha256"]=h
            data[name]=d
    a.out.write_text(json.dumps(data,indent=2)+"\n")

if __name__=="__main__":
    main()
