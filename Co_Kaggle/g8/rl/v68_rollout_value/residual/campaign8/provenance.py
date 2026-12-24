"""Campaign8 manifest/source hashes, frozen before any simulator outcome."""
import argparse,csv,json,pathlib,re,hashlib,sys
from datetime import datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
C6=HERE.parent/"campaign6"
sys.path.insert(0,str(C6))
from collect_dense import source_record as c6_source,sha
import collect

HORIZON=10
SMOKE_CASE="p8p26"
C6_MODEL_SHA="1c250d0e38e8ddcdfafc4e747c367fe9320d6ca85d236534e62f4609a4b1ccf1"

def read_manifest(path):
    with path.open() as f:rows=list(csv.DictReader(f,delimiter="\t"))
    collect.check(len(rows)==18 and len({r["case"] for r in rows})==18,"wrong number of cases")
    collect.check(sum(r["split"]=="train" for r in rows)==10 and sum(r["split"]=="holdout" for r in rows)==8,"wrong split")
    dates=[r["start"][:10] for r in rows]
    collect.check(len(set(dates))==18 and all(datetime.fromisoformat(r["start"]).weekday()<4 for r in rows),"dates not fresh unique Mon-Thu")
    for r in rows:
        collect.check(int(r["warm"])==8 and int(r["strata"])==4 and int(r["max_alternatives"])==3
            and (int(r["probe_steps"])-int(r["warm"]))%4==0,"sampling strata changed")
    collect.check({r["generator_seed"] for r in rows if r["split"]=="train" and r["generator_seed"]}=={"701","702"},"generated training split changed")
    collect.check({r["generator_seed"] for r in rows if r["split"]=="holdout" and r["generator_seed"]}=={"903","905"},"generated test split changed")
    return rows

def stratum_limits(r):
    warm=int(r["warm"]);probe=int(r["probe_steps"]);width=(probe-warm)//4
    return [(warm+i*width,warm+(i+1)*width) for i in range(4)]

def check_prior_dates(rows):
    used=set()
    # Read predeclared metadata only, not any paired/result file.
    for p in PROJECT.rglob("*.tsv"):
        if HERE in p.parents:continue
        with p.open() as f:
            for row in csv.DictReader(f,delimiter="\t"):
                if row.get("start","").startswith("2023-"):used.add(row["start"][:10])
    collect.check(not used&{r["start"][:10] for r in rows},"previous experiment day reused")
    return len(used)

def source_record(r,root,repo):
    if r["dataset"]!="campaign5":
        scenario=c6_source(r,root,repo)
    else:
        collect.check(r["split"]=="holdout" and r["generator_seed"] in ("903","905"),"unplanned generated blind")
        folder=root/"smart_buildings/training_scenarios"/r["scenario"]
        names=("config.gin","config.yaml","floor_plan.npy","zone_map.npy")
        scenario={k:sha(folder/k) for k in names}
        old=json.loads((C6.parent/"campaign5/generation/generated_screen.json").read_text())
        collect.check(r["generator_seed"]!=str(old["selected_seed"]) and scenario==old["candidates"][r["generator_seed"]]["files_sha256"],"generated geometry provenance mismatch")
    lay,weather=r["scenario"].split("/")
    sb=root/"smart_buildings"
    folder=sb/"training_scenarios"/r["scenario"]
    wx=re.findall(r"(?m)^weather_csv_path = '([^']+)'$", (folder/"config.gin").read_text())
    collect.check(len(wx)==1,"weather CSV binding missing or ambiguous")
    csv_path=(root/wx[0]).resolve()
    collect.check(root.resolve() in csv_path.parents and csv_path.is_file(),"weather source not local dataset")
    return dict(scenario_file_hashes=scenario,building_yaml_sha256=sha(sb/"buildings"/f"{lay}.yaml"),
                weather_yaml_sha256=sha(sb/"weather"/f"{weather}.yaml"),
                weather_csv_path=wx[0],weather_csv_sha256=sha(csv_path))

def make_lock(manifest,roots,repo,out):
    rows=read_manifest(manifest);old=check_prior_dates(rows)
    collect.check(sha(C6/"results/model.json")==C6_MODEL_SHA,"frozen C6 model changed")
    pin=dict(manifest_sha256=sha(manifest),followthrough_sha256=sha(HERE/"followthrough.tsv"),
             v68_notebook_sha256=collect.V68_SHA256,c6_model_sha256=C6_MODEL_SHA,
             c6_schema_sha256=sha(C6/"schema.json"),c6_feature_code_sha256=sha(C6/"dense_value.py"),
             c6_feature_archive_code_sha256=sha(C6/"feature_archive.py"),
             prior_unique_dates_excluded=old,smoke_case=SMOKE_CASE,horizon=HORIZON,
             cases={r["case"]:source_record(r,roots[r["dataset"]],repo) for r in rows})
    with out.open("x") as f:json.dump(pin,f,indent=2,allow_nan=False);f.write("\n")
    return pin

def verify_lock(manifest,r,root,repo):
    pin=json.loads((HERE/"source_hashes.json").read_text())
    collect.check(pin["manifest_sha256"]==sha(manifest) and pin["followthrough_sha256"]==sha(HERE/"followthrough.tsv")
        and pin["v68_notebook_sha256"]==collect.V68_SHA256 and pin["c6_model_sha256"]==sha(C6/"results/model.json")
        and pin["c6_schema_sha256"]==sha(C6/"schema.json") and pin["c6_feature_code_sha256"]==sha(C6/"dense_value.py")
        and pin["c6_feature_archive_code_sha256"]==sha(C6/"feature_archive.py"),"C8 frozen source/model/schema changed")
    got=source_record(r,root,repo)
    collect.check(got==pin["cases"][r["case"]],"C8 exact source mismatch")
    return got

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--stock",type=Path,required=True);p.add_argument("--campaign4-data",type=Path,required=True)
    p.add_argument("--campaign5-data",type=Path,required=True);p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--out",type=Path,default=HERE/"source_hashes.json")
    a=p.parse_args()
    roots={"stock":a.stock.resolve(),"campaign4":a.campaign4_data.resolve(),"campaign5":a.campaign5_data.resolve()}
    result=make_lock(a.manifest,roots,a.repo.resolve(),a.out)
    print("locked",len(result["cases"]),"cases, unique prior dates excluded",result["prior_unique_dates_excluded"],"source manifest SHA",sha(a.out))
