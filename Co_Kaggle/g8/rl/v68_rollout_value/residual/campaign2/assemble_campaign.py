"""Audit exact shared-state joins and assemble a complete planned campaign."""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"collector"))
sys.path.insert(0,str(PROJECT/"collector"))
from environment import snapshot
from assemble import manifest, require
from collect import COMPONENTS,V68_SHA256


def verify_case(preset, receipt, rows, mh):
    name=preset["case"]
    req=lambda ok,msg: require(ok,name+": "+msg)
    req(receipt["manifest_sha256"]==mh and receipt["notebook_sha256"]==V68_SHA256,"manifest/notebook mismatch")
    req(receipt["scenario"]==preset["scenario"] and receipt["seed"]==int(preset["seed"])
        and receipt["probe_steps"]==int(preset["probe_steps"]) and
        receipt["max_states"]==int(preset["max_states"]) and
        receipt["max_alternatives"]==int(preset["max_alternatives"]) and
        receipt["pristine_parent_action_checks"]==receipt["end_tick"],"preset mismatch")
    req(datetime.fromisoformat(receipt["actual_start"])==datetime.fromisoformat(preset["start"]),"reset timestamp mismatch")
    req(receipt["horizon"]==10 and receipt["pairs"]==len(rows)==len(receipt["rows"]),"pair mismatch")
    states=receipt["states"]
    req(len(states)<=receipt["max_states"],"too many sampled states")
    seen=set()
    counts={"paired":0,"same_gateway_as_incumbent":0,"same_gateway_as_prior_challenger":0}
    for st in states:
        sid=st["state_id"]
        req(sid==f"{name}:{st['tick']}:{st['ahu']}" and sid not in seen and st["matched_noop_steps"]==10,
            "state ID/control mismatch")
        attempts=st["attempts"]
        req(len(attempts)==len(st["selected_indices"])<=receipt["max_alternatives"]
            and [r["candidate_id"] for r in attempts]==st["selected_indices"]
            and set(st["selected_indices"])<=set(st["finite_distinct_candidate_indices"]),"candidate quota or finite feasibility mismatch")
        actual={st["parent_first_action_sha256"]}
        for att in attempts:
            status=att["status"]
            sha=att["first_action_sha256"]
            req(status in counts,"unknown attempt status")
            if status=="paired":
                req(sha not in actual,"gateway command not distinct")
                actual.add(sha)
            elif status=="same_gateway_as_incumbent":
                req(sha==st["parent_first_action_sha256"],"false no-op")
            else:
                req(sha in actual and sha!=st["parent_first_action_sha256"],"false duplicate")
            counts[status]+=1
        included=[r for r in rows if r["state_id"]==sid]
        selected=[a for a in attempts if a["status"]=="paired"]
        req(len(included)==len(selected)==st["retained_alternatives"],"missing state alternatives")
        for r,att in zip(included,selected):
            anchor=included[0]
            shared={k:v for k,v in r["features"].items() if not k.endswith("_alt")}
            anchor_shared={k:v for k,v in anchor["features"].items() if not k.endswith("_alt")}
            req(shared==anchor_shared and r["x"][:4]==anchor["x"][:4] and
                r["score_incumbent"]==anchor["score_incumbent"] and
                r["score_reference_p10"]==anchor["score_reference_p10"] and
                r["incumbent_parts"]==anchor["incumbent_parts"],
                "causal parent context differs across alternatives from the same state")
            req(r["state_alt_count"]==len(included) and r["candidate_id"]==r["challenger_index"]==att["candidate_id"] and
                r["challenger"]==att["challenger"] and r["incumbent_index"]==st["incumbent_index"] and
                r["incumbent"]==st["incumbent"] and r["load"]==st["load"],"row/state metadata mismatch")
        seen.add(sid)
    req(sum(counts.values())==receipt["selected"] and counts["paired"]==len(rows) and
        counts["same_gateway_as_incumbent"]==receipt["emitted_noops"] and
        counts["same_gateway_as_prior_challenger"]==receipt["gateway_duplicate_challengers"],"attempt count mismatch")
    req(len({(r["state_id"],r["candidate_id"]) for r in rows})==len(rows),"duplicate labels")
    by_state={s["state_id"]:s for s in states}
    for row,item in zip(rows,receipt["rows"]):
        st=by_state[row["state_id"]]
        req(row["case"]==name and row["split"]==preset["split"] and row["layout"]+"/"+row["weather"]==preset["scenario"] and
            row["reset_at"]==preset["start"] and row["date"]==preset["start"].split()[0],"row/manifest mismatch")
        req(item["state_id"]==row["state_id"] and item["candidate_id"]==row["candidate_id"] and
            row["tick"]==item["tick"]==st["tick"] and row["ahu"]==item["ahu"]==st["ahu"]
            and tuple(item["components"])==COMPONENTS,"pair receipt mismatch")
        req(datetime.fromisoformat(item["actual_followthrough_end"])==
            datetime.fromisoformat(item["actual_intervention_end"])+timedelta(minutes=45),"window mismatched")
        o=item["outcome_10"]; b,a,d=o["incumbent"],o["challenger"],o["delta"]
        req(len(a)==len(b)==len(d)==7 and o["n"]==10 and item["matched_noop_steps"]==10 and
            b==st["incumbent_component_totals"],"incumbent outcome not shared across state")
        req(all(isclose(v-u,w,rel_tol=1e-11,abs_tol=1e-14) for v,u,w in zip(a,b,d)),"component totals disagree")
        den=sum(b[:3])
        req(den>1e-12 and isclose(den,o["relative_to_incumbent_total"],rel_tol=1e-12),"normalization mismatch")
        req(len(row["adv_10"])==3 and all(isclose(v/den,w,rel_tol=1e-11,abs_tol=1e-14)
                                         for v,w in zip(d[:3],row["adv_10"])),"normalized label mismatch")
        req("adv_48" not in row and "adv_opening" not in row and len(row["features"])==45 and
            all(isfinite(x) for x in row["features"].values()) and len(row["x"])==7 and
            all(isfinite(x) and abs(x)<=8 for x in row["x"]),"invalid feature/label scope")
        for arm in ("incumbent","challenger"):
            q=row[f"score_{arm}"]; part=row[f"{arm}_parts"]
            req(isfinite(q) and max(part["total_by_corner"])==q and
                isclose(part["operating"]+part["terminal"],q,rel_tol=1e-12,abs_tol=1e-14),"native score decomposition mismatch")
    return dict(pairs=len(rows),attempted_states=len(states),retained_states=len({r["state_id"] for r in rows}),
                attempted_alt=receipt["selected"],noops=receipt["emitted_noops"],
                duplicate_challenger_gateways=receipt["gateway_duplicate_challengers"],
                actual_control_ticks=10*len(states),pristine_ticks=receipt["pristine_parent_action_checks"],
                modes={m:sum(r["load"]==m for r in rows) for m in ("heat-only","cool-only","mixed")})


def assemble(panel,out,manifest_file,repo):
    mh=hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    summaries={};rows=[]
    out.mkdir(parents=True,exist_ok=True)
    (out/"receipts").mkdir(exist_ok=True)
    for preset in manifest(manifest_file):
        name=preset["case"]
        path=panel/name/"receipt.json"
        if not path.is_file():
            raise ValueError(f"{name}: campaign incomplete (missing verified receipt)")
        receipt=json.loads(path.read_text())
        data=[json.loads(line) for line in (panel/name/"pairs.jsonl").read_text().splitlines()]
        summaries[name]=verify_case(preset,receipt,data,mh)
        (out/"receipts"/f"{name}.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
        rows.extend(data)
    (out/"pairs.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows))
    (out/"capture_summary.json").write_text(json.dumps(summaries,indent=2)+"\n")
    (out/"environment.json").write_text(json.dumps(snapshot(repo),indent=2)+"\n")
    print(f"Verified {len(rows)} distinct candidate labels across {len(summaries)} planned cases, "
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
