"""Audit source-fit replay identity, random prospective splits and exact long outcome labels."""
import argparse
import csv
from datetime import datetime,timedelta
import hashlib
import json
from math import isclose,isfinite
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"campaign3"))
sys.path.insert(0,str(PROJECT/"collector"))
from assemble_zones import verify_zone_rows
from collect_long import AUDIT,RANDOM_DEV,BLIND,audit_source,stratified_candidates
from environment import snapshot
from collect import COMPONENTS,V68_SHA256


def require(ok,msg):
    if not ok:raise ValueError(msg)


def endpoint(row):
    start=datetime.fromisoformat(row["start"])
    return datetime.combine(start.date()+timedelta(days=1),datetime.strptime("10:05","%H:%M").time())


def manifest(path):
    with path.open() as f: rows=list(csv.DictReader(f,delimiter="\t"))
    require(len(rows)==len({r["case"] for r in rows}) and bool(rows),"missing/duplicate cases")
    train=[r for r in rows if r["split"]=="train"]; test=[r for r in rows if r["split"]=="holdout"]
    require(len(train)+len(test)==len(rows) and train and test,"invalid split")
    def loc(r):
        l,w=r["scenario"].split("/");return l,w,w.rsplit("_",1)[0]
    layouts={loc(r)[0] for r in train};cities={loc(r)[2] for r in train};strips={loc(r)[1] for r in train}
    for r in test:
        l,w,c=loc(r)
        require(r["label_source"]==BLIND and w not in strips,"test strip/source overlap")
        kind=("known layout, known city" if l in layouts and c in cities else
              "known layout, unseen city" if l in layouts else
              "unseen layout, known city" if c in cities else "unseen layout and city")
        require(r["cohort"]==kind,"incorrect transfer cohort")
    for r in train:
        require(r["label_source"] in (AUDIT,RANDOM_DEV),"fit source not approved")
        if r["label_source"]==AUDIT:
            require(r["source_campaign"] in ("campaign3","campaign4"),"unsupported prior source")
            audit_source(r) # ensures source state is fit-only and exact declared selection
    # Fresh exposures must not overlap earlier research panel time intervals.
    oldfiles=[HERE.parent/f"campaign{i}/manifest.tsv" for i in (2,3,4)]
    oldfiles += [HERE.parent/"collector/panel.tsv",HERE.parent/"collector/mixed_addendum.tsv"]
    old=[]
    for f in oldfiles:
        with f.open() as stream:
            for r in csv.DictReader(stream,delimiter="\t"):
                start=datetime.fromisoformat(r["start"])
                old.append((loc(r)[2],start,start+timedelta(minutes=5*(int(r["probe_steps"])+49))))
    with (PROJECT/"collector/pilot_panel.tsv").open() as stream:
        for r in csv.DictReader(stream,delimiter="\t"):
            start=datetime.fromisoformat(r["start"])
            old.append((loc(r)[2],start,start+timedelta(minutes=5*313)))
    old.append(("fairbanks",datetime.fromisoformat("2023-11-28 05:45"),datetime.fromisoformat("2023-11-29 10:05")))
    for r in rows:
        if r["label_source"]==AUDIT:continue
        start=datetime.fromisoformat(r["start"]);end=endpoint(r)
        for city,a,b in old:
            if loc(r)[2]==city:
                require(end<a or b<start,"fresh case overlaps earlier research weather interval")
        for q in rows:
            if q["case"]==r["case"] or loc(q)[2]!=loc(r)[2]:continue
            require(end<datetime.fromisoformat(q["start"]) or endpoint(q)<start,"fresh case weather overlaps another long case")
    return rows


def verify_case(preset,receipt,rows,mh,generation,repo):
    req=lambda ok,msg:require(ok,preset["case"]+": "+msg)
    req(receipt["manifest_sha256"]==mh and receipt["notebook_sha256"]==V68_SHA256,"pin mismatch")
    req(receipt["scenario"]==preset["scenario"] and receipt["seed"]==int(preset["seed"]) and
        receipt["label_source"]==preset["label_source"] and receipt["scenario_source"]==preset["source"]
        and datetime.fromisoformat(receipt["actual_start"])==datetime.fromisoformat(preset["start"]),"preset mismatch")
    req(datetime.fromisoformat(receipt["fixed_end_sim_clock"])==endpoint(preset) and
        receipt["pristine_parent_action_checks"]==receipt["end_tick"],"fixed endpoint/parent mismatch")
    req(receipt["pairs"]==len(rows)==len(receipt["rows"]) and receipt["selected"]==len(rows)+receipt["emitted_noops"],
        "pair attempt count mismatch")
    seed=int(preset["generator_seed"]) if preset["generator_seed"] else None
    req(receipt["generator_seed"]==seed,"generator metadata mismatch")
    if seed is not None:
        req(seed==generation["selected_seed"] and preset["split"]=="holdout","unexpected procedural fit/seed")
        hashes=generation["candidates"][str(seed)]["files_sha256"]
        req(all(receipt["source_files_sha256"][k]==hashes[k] for k in ("config.gin","floor_plan.npy","zone_map.npy")),
            "generated config/geometry changed")
    else:
        folder=repo/"Co_Kaggle/g8/competition_material/Data/smart_buildings/training_scenarios"/preset["scenario"]
        req(all(hashlib.sha256((folder/k).read_bytes()).hexdigest()==v for k,v in receipt["source_files_sha256"].items()),
            "stock scenario source changed")
    st=receipt["state"]; events=receipt["considered_state_events"]
    old=audit_source(preset) if preset["label_source"]==AUDIT else None
    if old:
        req(st is not None and not events and receipt["source_case"]==preset["source_case"] and
            receipt["source_state_id"]==preset["source_state_id"] and
            receipt["source_receipt_sha256"]==old["receipt_sha256"] and receipt["source_data_sha256"]==old["data_sha256"]
            and st["selected_indices"]==old["indices"],"retrospective source join failed")
    else:
        req(all(receipt[k] is None for k in ("source_case","source_campaign","source_state_id","source_receipt_sha256","source_data_sha256")),
            "fresh case contains prior source metadata")
        accepted=[]
        for e in events:
            rng=random.Random(f"{preset['case']}:{preset['seed']}:{e['tick']}:{e['ahu']}:long-random")
            req(e["state_probability"]==.30 and e["draw"]==rng.random() and
                e["accepted"]==(e["draw"]<.30),"random state draw differs")
            if e["accepted"]:accepted.append(e)
        req(len(accepted)==int(st is not None) and (not accepted or events[-1]==accepted[0]),"state sampling not first accepted")
        if st is not None:
            e=accepted[0]
            req(st["tick"]==e["tick"] and st["ahu"]==e["ahu"] and st["state_probability"]==.30 and st["draw"]==e["draw"],
                "accepted state receipt differs")
            rng=random.Random(f"{preset['case']}:{preset['seed']}:{st['tick']}:{st['ahu']}:long-random")
            rng.random()
            choice=stratified_candidates(st["native_menu_indices"],rng)
            req(st["selected_indices"]==[j for j,_,_ in choice],"candidate stratum draw differs")
            planned={j:(kind,p) for j,kind,p in choice}
    if st is None:
        req(not rows and not receipt["selected"],"zero-activation case invented rows")
        return dict(pairs=0,opening=0,states=0,control_ticks=0,pristine_ticks=receipt["pristine_parent_action_checks"])
    menu=st["native_menu_indices"];scores=st["native_menu_scores"]
    req(len(menu)==len(scores)==len(set(menu)) and scores==sorted(scores) and all(isfinite(x) for x in scores)
        and len(st["selected_indices"])<=2 and set(st["selected_indices"])<=set(menu),"native menu mismatch")
    req(st["state_id"]==f"{preset['case']}:{st['tick']}:{st['ahu']}" and
        st["retained_alternatives"]==len(rows) and st["matched_noop_steps"]==receipt["end_tick"]-st["tick"],
        "state/control mismatch")
    req([v["candidate_id"] for v in st["attempts"]]==st["selected_indices"],"attempt identities missing")
    retained=[v for v in st["attempts"] if v["status"]=="paired"]
    req(len(retained)==len(rows) and [x["candidate_id"] for x in retained]==[x["candidate_id"] for x in rows],
        "retained candidate ordering mismatch")
    room_counts=verify_zone_rows(rows)
    controls={}
    for row,item,attempt in zip(rows,receipt["rows"],retained):
        req(row["case"]==preset["case"] and row["split"]==preset["split"] and row["layout"]+"/"+row["weather"]==preset["scenario"]
            and row["reset_at"]==preset["start"] and row["label_source"]==preset["label_source"],"row metadata drift")
        req(item["state_id"]==row["state_id"]==st["state_id"] and item["candidate_id"]==row["candidate_id"]
            and row["tick"]==item["tick"]==st["tick"] and row["ahu"]==item["ahu"]==st["ahu"]
            and tuple(item["components"])==COMPONENTS,"pair evidence mismatch")
        req(row["state_alt_count"]==len(rows) and row["selection_group"]==attempt["selection_group"] and
            row["native_menu_scores"]==scores and row["native_menu_indices"]==menu and menu[row["native_rank"]]==row["candidate_id"] and
            scores[row["native_rank"]]==row["score_challenger"],"row native menu/selection mismatch")
        if old:
            j=row["source_candidate_id"];short=old["rows"][j]
            req(row["source_case"]==preset["source_case"] and row["source_campaign"]==preset["source_campaign"] and
                row["source_state_id"]==preset["source_state_id"] and j==row["candidate_id"] and
                row["adv_10"]==short["adv_10"] and item["outcome_10"]==old["evidence"][j]["outcome_10"],
                "prior 50m label source mismatch")
        else:
            req(row["source_candidate_id"] is None and (row["selection_group"],row["p_candidate_within_stratum"])==planned[row["candidate_id"]],
                "fresh row stratum differs")
        req(item["matched_noop_steps"]==st["matched_noop_steps"] and
            datetime.fromisoformat(item["actual_followthrough_end"]).replace(tzinfo=None)==endpoint(preset),
            "actual fixed-end control window mismatch")
        start=datetime.fromisoformat(item["actual_intervention_end"])
        H=st["matched_noop_steps"]
        req(datetime.fromisoformat(item["actual_followthrough_end"])==start+timedelta(minutes=5*(H-1)),
            "truncated control trajectory")
        labels=[(10,"outcome_10"),(48,"outcome_48")]
        if item["next_opening"] is not None:
            k=row["opening_tick"];n=row["opening_n_steps"];opening=item["next_opening"]
            op=datetime.fromisoformat(opening["opening_tick_end"])
            req(k==st["opening_tick"] and opening["opening_tick_end"]==st["opening_tick_end"] and
                k>=12 and n==H and n>=k+12 and op.date()>start.date() and op==start+timedelta(minutes=5*k),
                "opening not verified or too short")
            labels.append(("opening","next_opening"))
        else:
            req("adv_opening" not in row and st["opening_tick"] is None,"unverified opening was labeled")
        for h,key in labels:
            o=item[key];b,a,d=o["incumbent"],o["challenger"],o["delta"]
            n=H if h=="opening" else h
            req(len(a)==len(b)==len(d)==7 and o["n"]==n,"component horizon mismatch")
            req(all(isclose(v-u,w,rel_tol=1e-11,abs_tol=1e-14) for v,u,w in zip(a,b,d)),"raw component mismatch")
            den=sum(b[:3])
            req(den>1e-12 and isclose(den,o["relative_to_incumbent_total"],rel_tol=1e-12) and
                len(row[f"adv_{h}"])==3 and all(isclose(v/den,w,rel_tol=1e-11,abs_tol=1e-14) for v,w in zip(d[:3],row[f"adv_{h}"])),
                "normalized long label mismatch")
            req(controls.setdefault(h,b)==b,"shared control sums differ across candidates")
            if h=="opening":req(b==st["incumbent_component_totals"],"full control total mismatch")
        for k in ("incumbent","challenger"):
            safe=item["safety"][k]
            req(safe["full"]["n"]==H and all(isfinite(safe["full"][v]) and safe["full"][v]>=0 for v in
                    ("worst_cold_K","worst_hot_K","cold_room_steps","hot_room_steps")),"safety full horizon invalid")
            req((safe["opening_first_hour"] is not None and safe["opening_first_hour"]["n"]==12)
                if item["next_opening"] is not None else safe["opening_first_hour"] is None,"opening safety mismatch")
        for arm in ("incumbent","challenger"):
            part=row[f"{arm}_parts"];q=row[f"score_{arm}"]
            req(isfinite(q) and max(part["total_by_corner"])==q and
                isclose(part["operating"]+part["terminal"],q,rel_tol=1e-12,abs_tol=1e-14),"native score decomposition mismatch")
    return dict(pairs=len(rows),opening=sum("adv_opening" in r for r in rows),states=int(bool(rows)),
                control_ticks=st["matched_noop_steps"],pristine_ticks=receipt["pristine_parent_action_checks"],
                label_source=preset["label_source"],room_counts=room_counts)


def assemble(panel,out,manifest_file,repo):
    generation=json.loads((HERE/"generation/generated_screen.json").read_text())
    mh=hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    summaries={};rows=[]
    out.mkdir(parents=True,exist_ok=True);(out/"receipts").mkdir(exist_ok=True)
    for r in manifest(manifest_file):
        name=r["case"];p=panel/name/"receipt.json"
        if not p.is_file():raise ValueError(f"{name}: campaign incomplete")
        rec=json.loads(p.read_text());data=[json.loads(i) for i in (panel/name/"pairs.jsonl").read_text().splitlines()]
        summaries[name]=verify_case(r,rec,data,mh,generation,repo)
        (out/"receipts"/f"{name}.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
        rows.extend(data)
    (out/"pairs.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows))
    (out/"capture_summary.json").write_text(json.dumps(summaries,indent=2)+"\n")
    (out/"environment.json").write_text(json.dumps(snapshot(repo),indent=2)+"\n")
    print(f"Verified {len(rows)} native long pairs, {sum('adv_opening' in r for r in rows)} observed next-opening labels across {len(summaries)} planned cases")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--repo",type=Path,default=Path.cwd())
    a=p.parse_args()
    assemble(a.panel,a.out,a.manifest,a.repo)
