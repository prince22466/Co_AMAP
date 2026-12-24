"""Audit policy-independent test acquisition and full-menu native context."""
import argparse
from datetime import datetime,timedelta
import hashlib
import json
from math import isclose,isfinite
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"campaign3"))
from assemble_zones import verify_case as verify_rooms, manifest, require, snapshot
from collect_active import FROZEN_SHA,stable_choice_probabilities


def fresh_manifest(path):
    fresh=manifest(path)
    older=[HERE.parent/"campaign2/manifest.tsv",HERE.parent/"campaign3/manifest.tsv",
           HERE.parent/"collector/panel.tsv",HERE.parent/"collector/mixed_addendum.tsv"]
    def city(r):return r["scenario"].split("/")[1].rsplit("_",1)[0]
    def bounds(r):
        reset=datetime.fromisoformat(r["start"])
        return reset,reset+timedelta(minutes=5*(int(r["probe_steps"])+49))
    for f in older:
        for a in fresh:
            for b in manifest(f):
                if city(a)!=city(b):continue
                a0,a1=bounds(a);b0,b1=bounds(b)
                require(a1<b0 or b1<a0, "fresh weather exposure overlaps prior campaign")
    for e in fresh:
        generated=e["source"]=="official_generated"
        require(e["source"] in ("stock","official_generated") and bool(e["generator_seed"])==generated,
                "generated-source metadata mismatch")
        if generated:
            seed=int(e["generator_seed"])
            require(e["scenario"].split("/")[0]==f"building_{seed:04d}","wrong generated layout seed")
            require((e["split"]=="train" and seed in (701,702)) or
                    (e["split"]=="holdout" and seed in (801,802)), "generated layout split crossed")
    return fresh


def verify_case(preset,receipt,rows,mh,generation):
    out=verify_rooms(preset,receipt,rows,mh)
    train=preset["split"]=="train"
    require(receipt["acquisition_model_sha256"]==(FROZEN_SHA if train else None),
            "lookup of learned acquisition model in holdout or wrong fit freeze")
    seed=int(preset["generator_seed"]) if preset["generator_seed"] else None
    require(receipt["scenario_source"]==preset["source"] and receipt["generator_seed"]==seed,"source metadata mismatch")
    if seed is not None:
        files=generation["scenario_pairs"][receipt["scenario"]]["files_sha256"]
        require(all(receipt["source_files_sha256"][k]==files[k] for k in ("config.gin","floor_plan.npy","zone_map.npy")),
                "generated scenario file hash mismatch")
    accepted=[]
    cover=active=0
    for event in receipt["acquisition_log"]:
        c,p,q=event["p_random_coverage"],event["p_active"],event["p_any_alt"]
        require(all(isfinite(v) and 0<=v<=1 for v in (c,p,event["p_include_conditional"],
                      event["draw_coverage"],event["draw_active"])) and
                isclose(c+(1-c)*p,event["p_include_conditional"],rel_tol=1e-12,abs_tol=1e-14),
                "conditional probability mismatch")
        if train:
            expected_cover=.30 if cover<receipt["max_states"]//2 else 0.
            require(q is not None and 0<=q<=1 and c==expected_cover and
                    p==(q if active<receipt["max_states"]-receipt["max_states"]//2 else 0.),
                    "fit acquisition quotas/probabilities mismatch")
        else:
            require(c==.35 and p==0. and q is None and event["frozen_best_index"] is None
                    and event["disagreement"] is None,"learned acquisition reached holdout")
        derived="random_coverage" if event["draw_coverage"]<c else "active_probability" if event["draw_active"]<p else None
        require(derived==event["accepted_acquisition_kind"],"state acceptance mismatch")
        if derived is not None:
            accepted.append(event)
            if derived=="random_coverage":cover+=1
            else:active+=1
    require(cover==receipt["random_coverage_states"] and active==receipt["active_probability_states"]
            and len(accepted)==len(receipt["states"]),"acquisition states/count mismatch")
    selected_rows={r["state_id"]:[] for r in rows}
    for r in rows:selected_rows[r["state_id"]].append(r)
    for st,event in zip(receipt["states"],accepted):
        menu=st["native_menu_indices"];scores=st["native_menu_scores"]
        require(st["acquisition"]==event and st["tick"]==event["tick"] and st["ahu"]==event["ahu"]
                and st["acquisition_kind"]==event["accepted_acquisition_kind"],"acquisition state join mismatch")
        require(menu and len(set(menu))==len(menu)==len(scores)==event["eligible_unique"]
                and all(isfinite(x) for x in scores) and scores==sorted(scores)
                and menu[0]==st["native_best_index"]==event["native_best_index"]==st["selected_indices"][0]
                and set(st["selected_indices"])<=set(menu)
                and st["candidate_sources"][str(menu[0])]=="native_minimum",
                "menu incomplete, native-best not included or wrong score order")
        logit=st["full_menu_frozen_logits"];prob=st["full_menu_frozen_choice_probs"]
        if train:
            require(len(menu)==len(logit)==len(prob),"incomplete acquisition logits")
            pv,pi=stable_choice_probabilities(logit)
            require(np.allclose(pv,prob,rtol=1e-12,atol=1e-14) and
                    isclose(1-pi,event["p_any_alt"],abs_tol=1e-14),"inconsistent full-menu acquisition probabilities")
        else:
            require(logit is None and prob is None and
                    set(st["candidate_sources"].values())<={"native_minimum","random_family_coverage"},
                    "heldout sampled learned preferences")
        for r in selected_rows.get(st["state_id"],[]):
            rank=r["native_rank"]
            require(r["acquisition_kind"]==st["acquisition_kind"] and r["proposal_source"]==st["candidate_sources"][str(r["candidate_id"])]
                    and r["native_menu_indices"]==menu and r["native_menu_scores"]==scores and menu[rank]==r["candidate_id"]
                    and scores[rank]==r["score_challenger"] and r["native_best_index"]==menu[0] and
                    r["p_state_include_conditional"]==event["p_include_conditional"] and
                    r["scenario_source"]==preset["source"] and r["generator_seed"]==seed,
                    "row acquisition metadata mismatch")
            require((r["frozen_model_logit"]==logit[rank] and r["frozen_choice_probability"]==prob[rank])
                    if train else r["frozen_model_logit"] is None and r["frozen_choice_probability"] is None,
                    "row acquisition probability mismatch")
    out.update(random_states=cover,active_states=active,
               considered_acquisition_events=len(receipt["acquisition_log"]),
               source=preset["source"],generator_seed=seed,
               native_top_retained=sum(r["native_rank"]==0 for r in rows))
    return out


def assemble(panel,out,manifest_file,repo):
    generation=json.loads((HERE/"generation/generated_scenarios.json").read_text())
    mh=hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    summaries={};rows=[]
    out.mkdir(parents=True,exist_ok=True)
    (out/"receipts").mkdir(exist_ok=True)
    for preset in fresh_manifest(manifest_file):
        name=preset["case"]; path=panel/name/"receipt.json"
        if not path.is_file():raise ValueError(f"{name}: campaign incomplete")
        rec=json.loads(path.read_text())
        if preset["source"]=="stock":
            folder=repo/"Co_Kaggle/g8/competition_material/Data/smart_buildings/training_scenarios"/preset["scenario"]
            require(all(hashlib.sha256((folder/k).read_bytes()).hexdigest()==rec["source_files_sha256"][k]
                        for k in ("config.gin","floor_plan.npy","zone_map.npy")),
                    "stock source changed in isolated data copy")
        data=[json.loads(line) for line in (panel/name/"pairs.jsonl").read_text().splitlines()]
        summaries[name]=verify_case(preset,rec,data,mh,generation)
        (out/"receipts"/f"{name}.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
        rows.extend(data)
    (out/"pairs.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows))
    (out/"capture_summary.json").write_text(json.dumps(summaries,indent=2)+"\n")
    (out/"environment.json").write_text(json.dumps(snapshot(repo),indent=2)+"\n")
    print(f"Verified {len(rows)} native candidate labels across {len(summaries)} cases; "
          f"{sum(x['actual_control_ticks'] for x in summaries.values())} native matched control ticks.")
    print(json.dumps({s:sum(r["split"]==s for r in rows) for s in ("train","holdout")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--repo",type=Path,default=Path.cwd())
    a=p.parse_args()
    assemble(a.panel,a.out,a.manifest,a.repo)
