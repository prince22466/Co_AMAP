"""Generate additional public-procedure scenarios in a fresh stock Data copy.

Uses the organizer's own floor generator defaults and scenario generator.
No original repository source, public stock scenario or hidden evaluator data is modified.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
SEEDS=(701,702,801,802)
PAIRS={
    "building_0701":("phoenix_2","fairbanks_3"),
    "building_0702":("atlanta_4","phoenix_7"),
    "building_0801":("minneapolis_1","denver_4"),
    "building_0802":("minneapolis_2","singapore_5"),
}
GENERATOR_FILES=(
    "run_floor_generator.py","run_scenario_generator.py",
    "smart_control/utils/config_generator.py","smart_control/utils/scenario_generator.py",
    "smart_control/utils/floor_generator.py","smart_control/utils/materials.py",
)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_worker(data):
    from smart_buildings.smart_control.utils.scenario_generator import load_scenario_from_parts,generate_scenario_from_config
    os.chdir(data)
    for b,weather in PAIRS.items():
        for w in weather:
            c=load_scenario_from_parts(f"smart_buildings/buildings/{b}.yaml",
                                       f"smart_buildings/weather/{w}.yaml",
                                       output_base_dir="smart_buildings/training_scenarios")
            result=generate_scenario_from_config(c)
            print("Generated",result["output_dir"],flush=True)


def generation_record(data):
    import numpy as np
    sb=data/"smart_buildings"
    cases={}
    for b,weather in PAIRS.items():
        for w in weather:
            folder=sb/"training_scenarios"/b/w
            zone=np.load(folder/"zone_map.npy")
            shape=np.load(folder/"floor_plan.npy").shape
            cases[f"{b}/{w}"]={
                "files_sha256":{n:sha(folder/n) for n in ("config.gin","config.yaml","floor_plan.npy","zone_map.npy")},
                "building_yaml_sha256":sha(sb/"buildings"/f"{b}.yaml"),
                "weather_yaml_sha256":sha(sb/"weather"/f"{w}.yaml"),
                "floor_plan_shape":list(shape),"zone_map_shape":list(zone.shape),
                "zone_map_distinct_labels":len(np.unique(zone))}
    return dict(generator_seeds=list(SEEDS),
                stock_source_repo_commit="dcde8b1401ed4f2089d5afff256dc84ca5e40df3",
                generator_source_sha256={f:sha(sb/f) for f in GENERATOR_FILES},
                scenario_pairs=cases)


def prepare(repo,out,record=None):
    original=repo/"Co_Kaggle/g8/competition_material/Data"
    shutil.copytree(original,out,ignore=shutil.ignore_patterns("__pycache__","metrics"),dirs_exist_ok=False)
    env=dict(os.environ,PYTHONPATH=str(out.resolve()),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMBA_NUM_THREADS="1",
             MPLCONFIGDIR=str((out/"mpl-cache").resolve()),XDG_CACHE_HOME=str((out/"cache").resolve()))
    subprocess.run([sys.executable,"-m","smart_buildings.run_floor_generator","--seeds",*map(str,SEEDS),
                    "--no-pdf","--output-dir","smart_buildings/buildings"],cwd=out,env=env,check=True)
    subprocess.run([sys.executable,str(HERE/"prepare_data.py"),"--worker","--out",str(out.resolve())],
                   cwd=out,env=env,check=True)
    r=generation_record(out)
    if record:
        record.parent.mkdir(parents=True,exist_ok=True)
        record.write_text(json.dumps(r,indent=2)+"\n")
    else:
        print(json.dumps(r,indent=2))
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--record",type=Path)
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.worker:generate_worker(a.out.resolve())
    else:prepare(a.repo.resolve(),a.out.resolve(),a.record.resolve() if a.record else None)


if __name__=="__main__":
    main()
