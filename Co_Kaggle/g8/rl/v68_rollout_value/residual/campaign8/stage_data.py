"""Lossless C8 evidence release. Canonical pairs retain every raw model input/target."""
import argparse,gzip,hashlib,json,math,shutil,tempfile
from pathlib import Path
from provenance import HERE,read_manifest,sha
from verify_short import verify_census,verify_replay
from collect_short import readrows

EPS=1e-12
MATERIAL=.001

def gzip_exact(src,dst):
    raw=src.read_bytes()
    with dst.open("xb") as f,gzip.GzipFile(filename="",mode="wb",fileobj=f,mtime=0) as g:g.write(raw)
    if gzip.decompress(dst.read_bytes())!=raw:raise ValueError("lossless trace verification failed")
    return dict(raw_bytes=len(raw),raw_sha256=hashlib.sha256(raw).hexdigest(),
                gzip_bytes=dst.stat().st_size,gzip_sha256=sha(dst))

def pair_metrics(p):
    y=p["adv_10"];ev=p["outcome_receipt"];b=ev["safety"]["incumbent"]["full"];a=ev["safety"]["challenger"]["full"]
    strict=all(a[k]<=b[k]+EPS for k in ("cold_room_steps","hot_room_steps","worst_cold_K","worst_hot_K"))
    joint=y is not None and y[0]<-EPS and y[1]<-EPS and y[2]<=EPS
    mat=joint and sum(y)<=-MATERIAL
    d=ev["outcome_10"]["delta"]
    return dict(case=p["case"],layout=p["layout"],weather=p["weather"],state_id=p["state_id"],candidate_index=p["candidate_index"],
        stratum=p["stratum"],template=p["challenger"]["candidate_template"],normalized_ECD=y,
        actual_weighted_ECD_delta=d[:3],actual_raw_kwh_delta=sum(d[3:5]),
        room_steps_delta=d[-2:],worst_cold_K_delta=a["worst_cold_K"]-b["worst_cold_K"],
        worst_hot_K_delta=a["worst_hot_K"]-b["worst_hot_K"],joint=joint,material_joint=mat,strict_material_joint=mat and strict)

def coverage(pairs):
    rr=[pair_metrics(v) for v in pairs]
    return dict(pairs=len(rr),states=len({v["state_id"] for v in rr}),normalized_labels=sum(v["normalized_ECD"] is not None for v in rr),
        lower_total=sum(v["normalized_ECD"] is not None and sum(v["normalized_ECD"])<-EPS for v in rr),
        joint_signs=sum(v["joint"] for v in rr),material_joint=sum(v["material_joint"] for v in rr),
        material_states=len({v["state_id"] for v in rr if v["material_joint"]}),
        strict_material_joint=sum(v["strict_material_joint"] for v in rr),
        strict_material_states=len({v["state_id"] for v in rr if v["strict_material_joint"]}),
        strict_material_layouts=sorted({v["layout"] for v in rr if v["strict_material_joint"]}),
        material_fraction=MATERIAL,rows=rr)

def stage(panel,combined,manifest,split,out):
    summary=json.loads((combined/"summary.json").read_text())
    phase=json.loads((panel/"phase.json").read_text())
    if summary["split"]!=split or phase["split"]!=split or summary["manifest_sha256"]!=sha(manifest) or phase["manifest_sha256"]!=sha(manifest):
        raise ValueError("wrong split/manifest")
    if split=="holdout" and not phase.get("frozen_model_sha256"):raise ValueError("no frozen paired model hash")
    if sha(combined/"pairs.jsonl")!=summary["pairs_sha256"]:raise ValueError("canonical pair hash mismatch")
    out.mkdir(parents=True,exist_ok=False)
    for name in ("summary.json","pairs.jsonl"):shutil.copyfile(combined/name,out/name)
    shutil.copyfile(panel/"phase.json",out/"phase.json")
    rows=[r for r in read_manifest(manifest) if r["split"]==split]
    case_summary={v["case"]:v for v in summary["cases"]}
    if list(case_summary)!=[r["case"] for r in rows]:raise ValueError("canonical case ordering differs")
    artifacts={};sources=[];allhash=hashlib.sha256();allsize=0
    for r in rows:
        src=panel/r["case"];c=verify_census(src/"census",r,manifest);rec,pairs=verify_replay(src/"replay",src/"census",r,manifest)
        slot=out/"cases"/r["case"];slot.mkdir(parents=True)
        for part,receipt_key in (("census","census_receipt_sha256"),("replay","replay_receipt_sha256")):
            sdir=src/part;ddir=slot/part;ddir.mkdir()
            if sha(sdir/"receipt.json")!=case_summary[r["case"]][receipt_key]:raise ValueError("receipt changed")
            shutil.copyfile(sdir/"receipt.json",ddir/"receipt.json")
            if part=="census":shutil.copyfile(sdir/"sample_plan.json",ddir/"sample_plan.json")
            names=("native_trace.jsonl","native_exogenous.json","menu_census.jsonl") if part=="census" else (
                "native_trace.jsonl","native_exogenous.json","menu_replay.jsonl","paired_trace.json")
            for name in names:
                dst=ddir/(name+".gz")
                artifacts[str(ddir.relative_to(out)/name)]=dict(packed=str(dst.relative_to(out)),**gzip_exact(sdir/name,dst))
        pfile=src/"replay/pairs.jsonl";raw=pfile.read_bytes();allhash.update(raw);allsize+=len(raw)
        sources.append(dict(case=r["case"],pairs=len(pairs),pairs_bytes=len(raw),pairs_sha256=rec["pairs_sha256"],
               states=len(rec["states"]),empty_strata=sum(s["status"]=="empty_stratum" for s in rec["strata"]),
               census_receipt_sha256=sha(src/"census/receipt.json"),replay_receipt_sha256=sha(src/"replay/receipt.json")))
    if allhash.hexdigest()!=sha(out/"pairs.jsonl") or allsize!=(out/"pairs.jsonl").stat().st_size:
        raise ValueError("canonical concatenation mismatch")
    index=dict(split=split,canonical_order="manifest split order; sampled stratum then selected candidate order",
       canonical_pairs_sha256=allhash.hexdigest(),canonical_pairs_raw_bytes=allsize,
       cases=sources,note="Each pair and full model feature arrays retained in canonical pairs.jsonl; case replay/pairs.jsonl is exact case-specific subset.")
    (out/"pair_index.json").write_text(json.dumps(index,indent=2)+"\n")
    (out/"trace_artifacts.json").write_text(json.dumps(artifacts,indent=2)+"\n")
    report=coverage(readrows(out/"pairs.jsonl"))
    (out/"coverage_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return index

def audit_release(out,manifest,split):
    """Reconstruct exact case-pair subsets and verified traces in scratch."""
    index=json.loads((out/"pair_index.json").read_text())
    arts=json.loads((out/"trace_artifacts.json").read_text())
    summary=json.loads((out/"summary.json").read_text())
    if index["split"]!=split or summary["split"]!=split or sha(out/"pairs.jsonl")!=index["canonical_pairs_sha256"]:
        raise ValueError("canonical release identity changed")
    by={}
    with (out/"pairs.jsonl").open("rb") as f:
        for line in f:by.setdefault(json.loads(line)["case"],[]).append(line)
    count=0;decoded=0;states=0
    with tempfile.TemporaryDirectory() as t:
        temp=Path(t)
        for src in index["cases"]:
            case=src["case"];r=next(v for v in read_manifest(manifest) if v["case"]==case and v["split"]==split)
            base=temp/case
            for part in ("census","replay"):
                d=base/part;d.mkdir(parents=True)
                release=out/"cases"/case/part
                shutil.copyfile(release/"receipt.json",d/"receipt.json")
                expected=src[f"{part}_receipt_sha256"]
                if sha(d/"receipt.json")!=expected:raise ValueError("case receipt changed")
                if part=="census":shutil.copyfile(release/"sample_plan.json",d/"sample_plan.json")
                prefix=f"cases/{case}/{part}/"
                for name,desc in arts.items():
                    if not name.startswith(prefix):continue
                    p=out/desc["packed"]
                    if sha(p)!=desc["gzip_sha256"] or p.stat().st_size!=desc["gzip_bytes"]:raise ValueError("packed artifact hash mismatch")
                    b=gzip.decompress(p.read_bytes())
                    if len(b)!=desc["raw_bytes"] or hashlib.sha256(b).hexdigest()!=desc["raw_sha256"]:raise ValueError("decoded artifact hash mismatch")
                    (d/name[len(prefix):]).write_bytes(b);decoded+=1
                if part=="replay":
                    (d/"pairs.jsonl").write_bytes(b"".join(by.get(case,[])))
                    if sha(d/"pairs.jsonl")!=src["pairs_sha256"]:raise ValueError("reconstructed exact case pair SHA mismatch")
            rec,pairs=verify_replay(base/"replay",base/"census",r,manifest)
            count+=len(pairs);states+=len(rec["states"])
    if count!=summary["pairs"] or decoded!=len(arts):raise ValueError("incomplete release audit")
    return dict(split=split,actual_pairs=count,sampled_states=states,lossless_trace_artifacts=decoded,
                canonical_pairs_sha256=sha(out/"pairs.jsonl"),model_phase_sha256=json.loads((out/"phase.json").read_text())["frozen_model_sha256"])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--split",choices=("train","holdout"),required=True)
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--panel",type=Path);p.add_argument("--combined",type=Path)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--audit-only",action="store_true")
    a=p.parse_args()
    if not a.audit_only:stage(a.panel,a.combined,a.manifest,a.split,a.out)
    audit=audit_release(a.out,a.manifest,a.split)
    (a.out/"release_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit,indent=2))
if __name__=="__main__":main()
