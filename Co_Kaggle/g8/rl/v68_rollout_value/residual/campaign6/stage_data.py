"""Preserve verified C6 measurement traces and raw-input provenance compactly.

The very large repeated factual feature JSONL stays in the working VM.
A separate exact transformed float64 archive is produced by model training.
No label, training example or float is rounded or omitted from that archive.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from assemble_dense import verify_case
from collect_dense import HERE,read_manifest,sha
from data_report import report

def gz_exact(source,target):
    h=hashlib.sha256();n=0
    with source.open("rb") as f,target.open("xb") as raw,gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as g:
        for buf in iter(lambda:f.read(1024*1024),b""):
            g.write(buf);n+=len(buf);h.update(buf)
    check=hashlib.sha256()
    with gzip.open(target,"rb") as g:
        for b in iter(lambda:g.read(1024*1024),b""):check.update(b)
    if check.hexdigest()!=h.hexdigest() or n!=source.stat().st_size:
        raise ValueError(f"raw artifact lossless check failed {source}")
    return dict(raw_sha256=h.hexdigest(),raw_bytes=n,gzip_sha256=sha(target),gzip_bytes=target.stat().st_size)

def stage(panel,combined,phase_dir,manifest,split,out):
    summary=json.loads((combined/"summary.json").read_text())
    phase=json.loads((phase_dir/"phase.json").read_text())
    if summary["split"]!=split or phase["phase"]!=split or summary["manifest_sha256"]!=sha(manifest) or phase["manifest_sha256"]!=sha(manifest):
        raise ValueError("split/manifest provenance mismatch")
    if split=="holdout" and not phase.get("frozen_model_sha256"):
        raise ValueError("blind stage lacks frozen model digest")
    out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(combined/"summary.json",out/"summary.json")
    shutil.copyfile(combined/"pairs.jsonl",out/"pairs.jsonl")
    shutil.copyfile(phase_dir/"phase.json",out/"phase.json")
    artifacts={};raw_sources=[];canonical_sha=hashlib.sha256();canonical_n=0
    rows=[r for r in read_manifest(manifest) if r["split"]==split]
    case_summary={r["case"]:r for r in summary["cases"]}
    for preset in rows:
        case=preset["case"];src=panel/case
        facts,pairs,rec=verify_case(preset,src,manifest)
        slot=out/"cases"/case;slot.mkdir(parents=True)
        if sha(src/"receipt.json")!=case_summary[case]["receipt_sha256"] or len(facts)!=case_summary[case]["factual_rows"]:
            raise ValueError("combined verified case mismatch")
        shutil.copyfile(src/"receipt.json",slot/"receipt.json")
        raw=src/"factual.jsonl"
        with raw.open("rb") as f:
            for chunk in iter(lambda:f.read(1024*1024),b""):
                canonical_sha.update(chunk);canonical_n+=len(chunk)
        raw_sources.append(dict(case=case,factual_rows=len(facts),factual_raw_bytes=raw.stat().st_size,
                                factual_sha256=rec["factual_sha256"],receipt_sha256=sha(src/"receipt.json"),
                                scenario=preset["scenario"],start=preset["start"],seed=int(preset["seed"]),
                                source=preset["dataset"],source_files_sha256=rec["source_files_sha256"]))
        for filename in ("native_trace.jsonl","native_exogenous.json","native_sensor_observed.json","paired_trace.json"):
            target=slot/(filename+".gz")
            artifacts[str(slot.relative_to(out)/filename)]={"packed":str(target.relative_to(out)),**gz_exact(src/filename,target)}
        del facts,pairs,rec
    if canonical_sha.hexdigest()!=sha(combined/"factual.jsonl") or canonical_n!=(combined/"factual.jsonl").stat().st_size:
        raise ValueError("canonical factual concatenation mismatch")
    index=dict(split=split,manifest_sha256=sha(manifest),canonical_factual_sha256=canonical_sha.hexdigest(),
               canonical_factual_raw_bytes=canonical_n,canonical_factual_rows=summary["factual_rows"],
               canonical_order="manifest split order; sorted (tick,ahu) within case",
               canonical_pairs_sha256=sha(out/"pairs.jsonl"),sources=raw_sources,
               note="Raw repeated causal JSONL is reproducible with pinned collectors; exact transformed float64 learner input/target archive is distinct, not claimed raw reconstruction.")
    (out/"raw_factual_index.json").write_text(json.dumps(index,indent=2,allow_nan=False)+"\n")
    (out/"trace_artifacts.json").write_text(json.dumps(artifacts,indent=2,allow_nan=False)+"\n")
    (out/"coverage_report.json").write_text(json.dumps(report(combined,split),indent=2,allow_nan=False)+"\n")
    return index

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--combined",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--split",choices=("train","holdout"),required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    res=stage(a.panel,a.combined,a.panel,a.manifest,a.split,a.out)
    print(json.dumps({k:v for k,v in res.items() if k!="sources"},indent=2))
if __name__=="__main__":main()
