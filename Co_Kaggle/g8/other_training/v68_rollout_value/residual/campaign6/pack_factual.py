"""Lossless compact factual JSONL, sharing repeated native building/tick context.

No downcast, float quantization or removal of any row. Output is ordinary gzip or XZ
over a context-deduplicated JSONL. Decoder reproduces original canonical byte
stream and verifies its SHA-256, count and size before exposing the file.
"""
import argparse
import gzip
import hashlib
import itertools
import json
import lzma
from pathlib import Path
import tempfile
import os

from schema import (FEATURE_SCHEMA, BUILDING_ZONE_NAMES, FOCAL_ZONE_NAMES, validate_features)

VERSION = "c6-factual-context-v1"
MASK_COLUMN = BUILDING_ZONE_NAMES.index("focal_ahu")
# Only reuse a field when its serialized values match the corresponding
# native whole-building column EXACTLY for this row. Recovery overrides,
# differing arithmetic or negative zero remain separate.
COLUMNS = dict(observed_K="observed_K", current_K="modeled_current_K",
               idle_K="idle_K", gain="gain", memory="memory", sigma="sigma",
               target_low_K="target_low_K", target_high_K="target_high_K",
               area_weight="area_share_within_ahu")
MAP = {FOCAL_ZONE_NAMES.index(k):BUILDING_ZONE_NAMES.index(v) for k,v in COLUMNS.items()}

def dump(value):
    return json.dumps(value,allow_nan=False,separators=(",",":")).encode("utf-8")+b"\n"

def same(a,b):
    # JSON canonical bytes catch -0.0 vs +0.0 and preserve field ordering.
    return dump(a)==dump(b)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def compact_group(rows, keys):
    if not rows:raise ValueError("empty group")
    for row in rows:
        validate_features(row)
        if list(row)!=keys or row["role"]!="native":raise ValueError("factual row schema/order changed")
    excluded={"building_zone_features","focal_zone_features",*FEATURE_SCHEMA}
    common={k:rows[0][k] for k in keys if k not in excluded
            and all(same(rows[0][k],r[k]) for r in rows[1:])}
    group_whole=None
    compact=[]
    for row in rows:
        whole=[list(v) for v in row["building_zone_features"]]
        lo,hi=row["room_slice"]
        if [v[MASK_COLUMN] for v in whole] != [float(lo<=i<hi) for i in range(len(whole))]:
            raise ValueError("focal mask mismatch")
        for v in whole:v[MASK_COLUMN]=0.
        if group_whole is None:group_whole=whole
        elif not same(group_whole,whole):raise ValueError("same building/tick context differs beyond focal mask")
        focal=row["focal_zone_features"]
        reuse=[c for c,bc in MAP.items() if same([v[c] for v in focal],[v[bc] for v in whole[lo:hi]])]
        omitted=set(reuse)
        cr=dict(fields={k:row[k] for k in keys if k not in excluded and k not in common},
                reuse_columns=reuse,focal_remaining=[[v for i,v in enumerate(r) if i not in omitted] for r in focal])
        compact.append(cr)
    return dict(common=common,whole=group_whole,rows=compact)

def expand_group(group, keys):
    common=group["common"];base=group["whole"]
    for entry in group["rows"]:
        row={**FEATURE_SCHEMA,**common,**entry["fields"]}
        lo,hi=row["room_slice"]
        whole=[list(v) for v in base]
        for i in range(len(whole)):whole[i][MASK_COLUMN]=float(lo<=i<hi)
        reuse=set(entry["reuse_columns"])
        if not reuse.issubset(MAP):raise ValueError("unknown packed column")
        focal=[]
        for k,r in enumerate(entry["focal_remaining"]):
            it=iter(r);full=[]
            for j in range(len(FOCAL_ZONE_NAMES)):
                full.append(whole[lo+k][MAP[j]] if j in reuse else next(it))
            if next(it,None) is not None:raise ValueError("too many packed columns")
            focal.append(full)
        row.update(building_zone_features=whole,focal_zone_features=focal)
        validate_features(row)
        if set(row)!=set(keys):raise ValueError("restored row schema mismatch")
        yield {k:row[k] for k in keys}

def encoded_writer(target, raw):
    if target.suffix==".xz":
        return lzma.LZMAFile(raw,"wb",format=lzma.FORMAT_XZ,preset=6)
    return gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0)

def encoded_reader(source):
    return lzma.open(source,"rb") if source.suffix==".xz" else gzip.open(source,"rb")

def pack(source, target):
    """Stream tick groups; verify group expansion before committing compressed bytes."""
    source=Path(source);target=Path(target)
    if target.exists():raise FileExistsError(target)
    h=hashlib.sha256();nbytes=rows=groups=0;keys=None
    def records(f):
        nonlocal nbytes, rows
        for line in f:
            r=json.loads(line)
            if dump(r)!=line:raise ValueError("input not canonical factual JSONL")
            h.update(line);nbytes+=len(line);rows+=1
            yield r
    with source.open("rb") as f,target.open("xb") as raw,encoded_writer(target,raw) as g:
        for _, seq in itertools.groupby(records(f),lambda r:(r["case"],r["tick"])):
            local=list(seq)
            if keys is None:
                keys=list(local[0])
                g.write(dump(dict(format=VERSION,row_keys=keys,feature_schema=FEATURE_SCHEMA)))
            group=compact_group(local,keys)
            if [dump(r) for r in expand_group(group,keys)] != [dump(r) for r in local]:
                raise ValueError("lossless expansion check failed")
            g.write(dump(group));groups+=1
        if keys is None:raise ValueError("empty corpus")
        trailer=dict(rows=rows,groups=groups,original_bytes=nbytes,original_sha256=h.hexdigest())
        g.write(dump({"trailer":trailer}))
    return dict(**trailer,packed_bytes=target.stat().st_size,packed_sha256=sha(target),format=VERSION)

def unpack(source,target):
    """Verify exact original SHA before installing the reconstructed JSONL."""
    source=Path(source);target=Path(target);h=hashlib.sha256()
    nbytes=rows=groups=0;trailer=None
    target.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=target.name+".unpack-",dir=target.parent)
    try:
        with os.fdopen(fd,"wb") as out,encoded_reader(source) as g:
            header=json.loads(next(g))
            if header["format"]!=VERSION or header["feature_schema"]!=FEATURE_SCHEMA:raise ValueError("packed schema mismatch")
            keys=header["row_keys"]
            for line in g:
                v=json.loads(line)
                if "trailer" in v:
                    if trailer is not None:raise ValueError("duplicate trailer")
                    trailer=v["trailer"]
                    continue
                if trailer is not None:raise ValueError("data after trailer")
                for row in expand_group(v,keys):
                    b=dump(row);h.update(b);out.write(b);nbytes+=len(b);rows+=1
                groups+=1
        expected=dict(rows=rows,groups=groups,original_bytes=nbytes,original_sha256=h.hexdigest())
        if trailer!=expected:raise ValueError("decoded bytes/hash/count differ from original")
        if target.exists():
            if sha(target)!=h.hexdigest():raise ValueError("refusing to overwrite differing existing corpus")
            os.unlink(tmp)
        else:
            os.replace(tmp,target)
        return expected
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("pack","unpack"));p.add_argument("source",type=Path);p.add_argument("target",type=Path)
    p.add_argument("--receipt",type=Path)
    a=p.parse_args()
    result=(pack if a.mode=="pack" else unpack)(a.source,a.target)
    if a.receipt:a.receipt.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
