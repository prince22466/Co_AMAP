"""Generate one compute-screened additional public-procedure blind layout in an isolated copy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
SEED_BATCHES=((903,),(904,905,906))
WEATHER="minneapolis_3"
SOURCE_FILES=("run_floor_generator.py","run_scenario_generator.py","smart_control/utils/config_generator.py",
              "smart_control/utils/scenario_generator.py","smart_control/utils/floor_generator.py","smart_control/utils/materials.py")


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def record(data):
    sb=data/"smart_buildings"; candidates={}
    for seed in sum(SEED_BATCHES,()):
        name=f"building_{seed:04d}"; path=sb/"training_scenarios"/name/WEATHER
        if not (path/"floor_plan.npy").is_file():
            candidates[str(seed)]={"status":"generation_failed"}
            continue
        a=np.load(path/"floor_plan.npy",mmap_mode="r")
        candidates[str(seed)]=dict(status="generated",shape=list(a.shape),grid_cells=int(a.size),
             building_yaml_sha256=sha(sb/"buildings"/f"{name}.yaml"),
             files_sha256={k:sha(path/k) for k in ("config.gin","config.yaml","floor_plan.npy","zone_map.npy")})
    valid=[(v["grid_cells"],int(k)) for k,v in candidates.items() if v["status"]=="generated"]
    chosen=min(valid)[1] if valid else None
    return dict(source_repo_commit="dcde8b1401ed4f2089d5afff256dc84ca5e40df3",
                generator_source_sha256={k:sha(sb/k) for k in SOURCE_FILES},
                seed_batches=[list(x) for x in SEED_BATCHES],weather=WEATHER,
                compute_screen="smallest generated grid cell count, tie seed; no outcome used",
                selected_seed=chosen,candidates=candidates)


def prepare(repo,out):
    shutil.copytree(repo/"Co_Kaggle/g8/competition_material/Data",out,
                    ignore=shutil.ignore_patterns("__pycache__","metrics"),dirs_exist_ok=False)
    env=dict(os.environ,PYTHONPATH=str(out.resolve()),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
             MKL_NUM_THREADS="1",NUMBA_NUM_THREADS="1",MPLCONFIGDIR=str((out/"mpl-cache").resolve()),
             XDG_CACHE_HOME=str((out/"cache").resolve()))
    for batch in SEED_BATCHES:
        subprocess.run([sys.executable,"-m","smart_buildings.run_floor_generator","--seeds",*map(str,batch),
                        "--no-pdf","--output-dir","smart_buildings/buildings"],cwd=out,env=env,check=True)
    for seed in sum(SEED_BATCHES,()):
        # Preserve geometry-generation failure; never choose based on measured HVAC result.
        subprocess.run([sys.executable,"-m","smart_buildings.run_scenario_generator","--buildings",f"building_{seed:04d}",
                        "--weathers",WEATHER,"--output-dir","smart_buildings/training_scenarios"],cwd=out,env=env)
    result=record(out)
    expected=json.loads((HERE/"generation/generated_screen.json").read_text())
    if result!=expected:raise ValueError("official generated scenario geometry/hash reproduction differs")
    print("All geometry-screen input records reproduce exactly.")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    prepare(a.repo.resolve(),a.out.resolve())
