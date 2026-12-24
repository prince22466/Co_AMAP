"""Reproduce the external-data feasibility audit, not model training or inference.

Acquire source files from the original public repositories (URLs in README).
Run `python audit_source.py --robod-dir /path/to/ROBOD/Data --out private_dir
                 --wind /path/to/windesheim_raw_properties.parquet`.
This writes count-only private research panels; don't commit raw/source records.
"""
from pathlib import Path
from datetime import datetime, timedelta
from collections import Counter
import argparse, csv, hashlib, json, math

ROBOD_BLOBS = (
    "4072137dbee776d6d1314b268af0584a6c934e76",
    "3a27ff492e212be226cc06cf08e8ae32a2495849",
    "04d8ad5f50569c6d9dbcfd6d49fe42def5cac848",
    "a781dc27d8135e0dc262f864e99e72ed29763da1",
    "9f7bdd363b5923b925c4d286d58bc777e269ebbd",
)
ROOM_AREAS_M2=(118.6,53.7,98.4,141.9,182.8)
ROOM_CAPACITY_SEATS=(40,40,15,25,36)
ROOM_USE=("lecture","lecture","administration","research","library")
WIND_BLOB="ea9614246626f53f9d985155ef269b1fccc3a996"
WIND_SHA256="a733788a76af9cfdb9901cab624a83832ddc39d54deb76872f5c09597c29edbe"

def hash_blob(p):
    data=p.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()

def sha256(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def parse_count(value):
    v=float(value)
    assert math.isfinite(v) and v.is_integer() and v>=0, ("invalid count",value)
    return int(v)

def parse_timestamp(value):
    # Source format YYYY-MM-DD HH:MM +08:00 (recorded sample time).
    value=value.strip().replace(" +0800","+08:00").replace(" +08:00","+08:00")
    t=datetime.fromisoformat(value)
    assert t.utcoffset()==timedelta(hours=8) and t.minute%5==0 and not(t.second or t.microsecond)
    return t

def write_panel(p,rows,header):
    with p.open("w",newline="") as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)

def audit_robod(source,out):
    info=[];maps=[]
    for i,expected in enumerate(ROBOD_BLOBS,1):
        p=source/f"combined_Room{i}.csv";assert hash_blob(p)==expected, f"source blob mismatch: {p}"
        rows={};missing=Counter();intervals=Counter();prev=None
        with p.open(newline="") as f:
            reader=csv.DictReader(f);columns=reader.fieldnames
            for row in reader:
                for k,v in row.items():
                    if v is None or v.strip().lower() in ("","nan","na","#n/a","none","null"): missing[k]+=1
                t=parse_timestamp(row["timestamp"]);assert t not in rows
                n=parse_count(row["occupant_count"])
                assert parse_count(row["occupant_presence"])==int(n>0)
                if prev is not None: intervals[(t-prev).total_seconds()/60]+=1
                rows[t]=n;prev=t
        maps.append(rows)
        dates=Counter(t.date().isoformat() for t in rows)
        q=out/f"robod_room{i}_count.csv"
        write_panel(q,((t.isoformat(),n) for t,n in sorted(rows.items())),("timestamp","occupant_count"))
        info.append(dict(room=i, use=ROOM_USE[i-1], area_m2=ROOM_AREAS_M2[i-1],
                         seating_capacity=ROOM_CAPACITY_SEATS[i-1],rows=len(rows),columns=columns,
                         complete_dates=sorted(d for d,n in dates.items() if n==288),
                         missing=missing, count_min=min(rows.values()),count_max=max(rows.values()),
                         outside_K3=sum(n>3 for n in rows.values()), intervals_minutes=intervals,
                         source_git_blob=expected,derived_sha256=sha256(q)))
    common=sorted(set.intersection(*(set(m) for m in maps)))
    days=Counter(t.date().isoformat() for t in common)
    q=out/"robod_all5_count_panel.csv"
    write_panel(q,((t.isoformat(),*(m[t] for m in maps)) for t in common),
                ["timestamp",*(f"room_{i}_count" for i in range(1,6))])
    return dict(rooms=info,all5=dict(rows=len(common),dates=sorted(days),
                    complete_dates=sorted(d for d,n in days.items() if n==288),
                    outside_K3_any_room=sum(any(m[t]>3 for m in maps) for t in common),
                    derived_sha256=sha256(q)),protocol="all temporally shared complete source dates, no count-driven selection")

def audit_wind(p):
    import pandas as pd
    assert hash_blob(p)==WIND_BLOB and sha256(p)==WIND_SHA256
    d=pd.read_parquet(p,columns=["occupancy__p","id","source","timestamp"]).reset_index()
    all_sources=d.groupby("source",observed=True).size().astype(int).to_dict()
    d=d[d.source.astype(str)=="xovis"]
    groups=[];times=[]
    for rid,g in d.groupby("id",observed=True):
        g=g.sort_values("timestamp")
        t=g.timestamp;v=g[g.occupancy__p.notna()];counts=v.occupancy__p
        times.append(set(v.timestamp))
        groups.append(dict(room=int(rid),rows=len(g),valid=len(v),duplicates=int(t.duplicated().sum()),
                           first=t.min().isoformat(),last=t.max().isoformat(),
                           intervals_minutes={str(k):int(n) for k,n in (t.diff().dt.total_seconds()/60).value_counts().items()},
                           max_count=int(counts.max()),min_count=int(counts.min()),
                           outside_K3=int((counts>3).sum()),negative=int((counts<0).sum())))
    common=sorted(set.intersection(*times));days=Counter(t.date().isoformat() for t in common)
    return dict(source_git_blob=WIND_BLOB,source_sha256=WIND_SHA256,source_bytes=p.stat().st_size,
                license="CC BY 4.0",source_rows=all_sources,xovis_rooms=groups,
                concurrent_rows=len(common),concurrent_per_local_date=days,
                conclusion="Mixed 5/15-min native intervals, only one partial day of 3-room overlap; no exact complete 5-min panel.")

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--robod-dir",type=Path);a.add_argument("--wind",type=Path)
    a.add_argument("--out",type=Path,required=True);args=a.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    results={}
    if args.robod_dir: results["robod"]=audit_robod(args.robod_dir,args.out)
    if args.wind: results["windesheim"]=audit_wind(args.wind)
    (args.out/"external_data_audit.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2))
