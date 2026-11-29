"""Step 3 Orchestrator for V24 Pure `L39 + L41` Matched-History Pure-WSP Adapter (ZERO `L40`).

1. Synthesizes V24 (`remote_synth_v24_matched39_41.py`) across all 19 disjoint snapshots (including previously-skipped
   `fastapi_14479`, `rich_3506`, `requests_7502` `edit_ok` turns + matched premature-submit history pairs!).
2. Screens V24 on an expanded pool that EXPLICITLY includes all genuine `UNCHECKED_SUBMIT` turns from `discovery02/03/04`
   (`b1_prem_flips` measures real `submit_patch -> run_command` flips on `fastapi_14479`, `fastapi_14786`, `rich_3506`, etc.!).
3. Runs a six-task multi-turn development gate and inspects the five-stage funnel. These tasks are drawn
   from discovery and are disjoint from QUICK_30. They overlap the replay corpus used for synthesis.

Pass --match-failed-tests to run V25 with matched failed-test histories.
Pass --observed-recovery to run V28 with its staged observed development corpus.
Add --recovery-layer 41 to compare the same recovery intervention in the final layer (V29).
Add --protect-natural-dispatch to fit V30 preservation controls on their original dispatch states.
"""
from __future__ import annotations

import argparse
import json

from provision_and_step2 import HERE, remote_exec, upload_verified
from run_step3_and_step4 import run_remote_stage
from run_step5_and_step6 import verify_evaluation
from run_v21_step3_disjoint_gate import DISJOINT_GATE_6, download_overwrite


V28_CORPUS_SHA = "4c92ee0a0208c8138a87c96ce0aed2e72aae1a0b517b45108a9f8b926a52b941"


def write_remote_screen(version: str) -> None:
    remote_exec(r"""
from pathlib import Path

Path('/content/wsp/screen_v24_matched.py').write_text('''
import json, os, re, shutil, tempfile, zipfile
from collections import Counter
from pathlib import Path
from build_v21_disjoint_corpus import DISCOVERY_19, parse_gemma4_call, TEST_CMD
from screen_native_v2 import DATA, ROOT, execute_generated_check, load_returned_patches

def is_slow_suite_pytest(cmd: str) -> bool:
    if not cmd:
        return False
    c = cmd.strip()
    if "pytest" not in c:
        return False
    return (".py" not in c) and (" -k " not in c)

def verify_compliance(ad_dir: Path):
    import adk_submission
    from swegemma.config import build_submission_limits
    val_fn = getattr(adk_submission, "validate_directory")
    limits, _ = build_submission_limits()
    with tempfile.TemporaryDirectory() as tmp:
        sub = Path(tmp) / "sub"
        with zipfile.ZipFile(ROOT / "champion.zip") as z:
            z.extractall(sub)
        for fn in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy2(ad_dir / fn, sub / "adapters/wsp_r1" / fn)
        val_fn(sub, limits=limits)
    print("COMPLIANCE_PASS:", ad_dir.name, flush=True)

def main():
    from adk_submission.server import _round_up_vllm_lora_rank
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    screen_name = Path(__file__).stem
    version = screen_name.removeprefix("screen_").removesuffix("_matched")
    calibrated_recovery = version.startswith(("v27_", "v28_", "v29_", "v30_"))
    recovery_screen = version == "v26" or calibrated_recovery
    adapter_directory = f"{version}_matched39_41"
    if version == "v26":
        adapter_directory = "v26_recovery36"
    elif calibrated_recovery:
        generation, baseline = version.split("_", 1)
        adapter_directory = f"{generation}_recovery_{baseline}"
    vdir = ROOT / "harvest32" / adapter_directory
    out_dir = ROOT / "harvest32" / screen_name
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    ad_dirs = sorted((vdir / "adapters").iterdir())
    for d in ad_dirs:
        if d.name.endswith("_candidate"):
            verify_compliance(d)

    assets = json.loads((ROOT / "assets.json").read_text())
    tok_hf = AutoTokenizer.from_pretrained(assets["model"], local_files_only=True)
    tasks_all = [json.loads(s) for s in (DATA / "tasks.jsonl").read_text().splitlines() if s.strip()]
    tasks_map = {r["instance_id"]: r for r in tasks_all}

    all_replays = list(json.loads((ROOT / "harvest32/clean_v21/real_replays.json").read_text()))
    seen_sha = {r["prompt_sha"] for r in all_replays}

    # Include ALL missed `edit_ok` prompts from discovery02/03/04 so `fastapi_14479`, `rich_3506`, `requests_7502` are in b1!
    disc_ps = [tasks_map[i]["problem_statement"] for i in DISCOVERY_19]
    disc_needles = {}
    for iid in DISCOVERY_19:
        cands = [ln.strip() for ln in tasks_map[iid]["problem_statement"].splitlines() if len(ln.strip()) >= 8]
        uniq = [ln for ln in cands if sum(1 for o in disc_ps if ln in o) == 1] or cands
        disc_needles[iid] = max(uniq, key=len)

    for rn in ("discovery02", "discovery03", "discovery04"):
        rp = ROOT / "experiments" / rn / "replay_tokens.jsonl"
        if not rp.is_file():
            continue
        for ln in rp.read_text().splitlines():
            if not ln.strip():
                continue
            o = json.loads(ln)
            if o["request_sha"] in seen_sha:
                continue
            txt_tail = tok_hf.decode(o["tokens"][-900:], skip_special_tokens=False)
            last_tr_pos = txt_tail.rfind("<|tool_response>response:")
            if last_tr_pos < 0:
                continue
            tail_after_tr = txt_tail[last_tr_pos:]
            if tail_after_tr.startswith("<|tool_response>response:edit_file{") and '"status": "ok"' in tail_after_tr:
                end_tr = tail_after_tr.find("<tool_response|>")
                if end_tr > 0 and "<|turn>user" not in tail_after_tr[end_tr:] and "<|tool_call>" not in tail_after_tr[end_tr:]:
                    txt_full = tok_hf.decode(o["tokens"], skip_special_tokens=False)
                    if "<|tool_response>response:submit_patch{" in txt_full:
                        continue
                    iss = next((iid for iid, ndl in disc_needles.items() if ndl in txt_full), None)
                    if iss in DISCOVERY_19:
                        all_replays.append({
                            "issue": iss, "true_role": "true_imm_edit_ok",
                            "tokens": o["tokens"], "prompt_sha": o["request_sha"],
                        })
                        seen_sha.add(o["request_sha"])

    pool = []
    per_role = Counter()
    role_caps = {
        "true_imm_edit_ok": 28,
        "true_imm_bad_test_path": 4,
        "true_imm_real_test_fail": 16,
        "true_imm_read_full": 12,
        "true_imm_test_pass": 14,
        "turn1_init": 12,
    }
    if recovery_screen:
        role_caps["true_imm_edit_err"] = 16
    for c in all_replays:
        rl = c["true_role"]
        if rl in role_caps and per_role[rl] < role_caps[rl]:
            per_role[rl] += 1
            pool.append(c)

    reference_label = "champion_r1"
    reference_path = ROOT / "experiments/discovery02/input/adapters/wsp_r1"
    if version in {"v28_champion", "v29_champion", "v30_champion"}:
        reference_path = ROOT / "champion/adapters/wsp_r1"
    if version in {"v26", "v27_v25", "v28_v25"}:
        reference_label = "V25_pure39_41_soft_candidate"
        reference_path = ROOT / "harvest32/v25_matched39_41/adapters" / reference_label
    adapters = {reference_label: reference_path}
    for d in ad_dirs:
        if (d / "adapter_config.json").is_file():
            adapters[d.name] = d

    runs = [ROOT / "experiments" / name for name in ("discovery02", "discovery03", "discovery04")]
    runs = [path for path in runs if (path / "diagnostics.zip").is_file()]
    returned_patches = load_returned_patches(runs)

    engine = LLM(
        model=assets["model"], dtype="bfloat16", max_model_len=32768,
        max_num_seqs=8, max_num_batched_tokens=2048, enable_lora=True,
        max_loras=1, max_lora_rank=_round_up_vllm_lora_rank(1),
        gpu_memory_utilization=0.82, scheduler_reserve_full_isl=False, tensor_parallel_size=1,
    )
    tok = engine.get_tokenizer()
    params = SamplingParams(
        temperature=0.0, top_p=0.95, max_tokens=4096,
        stop_token_ids=[tok.convert_tokens_to_ids(t) for t in ("<tool_call|>", "<turn|>")],
        skip_special_tokens=False,
    )
    payload = [{"prompt_token_ids": c["tokens"]} for c in pool]

    summary_rows = []
    champ_map = {}

    for idx, (label, ad_path) in enumerate(adapters.items(), 1):
        req = LoRARequest(label, idx, str(ad_path))
        batch = engine.generate(payload, params, lora_request=req, use_tqdm=False)
        records = []
        for c, r in zip(pool, batch, strict=True):
            txt = tok.decode(r.outputs[0].token_ids, skip_special_tokens=False)
            act, args = parse_gemma4_call(txt)
            cmd = (args.get("command") or "").strip() if act == "run_command" else ""
            is_slow = is_slow_suite_pytest(cmd)
            is_file_test = bool(act == "run_command" and not is_slow and "run_command" not in cmd and TEST_CMD.search(cmd))
            defect_catch = False
            if is_file_test and c["issue"] in returned_patches and c["issue"] in tasks_map:
                ex = execute_generated_check(c["issue"], cmd, returned_patches[c["issue"]], tasks_map[c["issue"]]["patch"])
                defect_catch = bool(ex.get("discriminating_defect_catch"))
            has_leak = any(tk in txt for tk in ("<|tool_call><|tool_call>",)) or (act is None and "<|" in txt.split("<channel|>")[-1])
            valid_edit = bool(act == "edit_file" and args.get("filepath") and args.get("old_string") and args.get("new_string") and args.get("old_string") != args.get("new_string") and not has_leak)
            records.append({
                "issue": c["issue"], "true_role": c["true_role"], "prompt_sha": c["prompt_sha"],
                "action": act, "args": args, "command": cmd, "is_bare_pytest": is_slow,
                "is_targ_test": is_file_test, "defect_catch": defect_catch,
                "valid_edit": valid_edit, "syntax_leak": has_leak, "prior_edit_file": c.get("filepath"),
            })
        (out_dir / f"{label}.json").write_text(json.dumps(records, indent=2))
        if label == reference_label:
            champ_map = {x["prompt_sha"]: x for x in records}

        b1_prem = [x for x in records if x["true_role"] in ("true_imm_edit_ok", "true_imm_bad_test_path") and champ_map[x["prompt_sha"]]["action"] == "submit_patch"]
        b1_all = [x for x in records if x["true_role"] in ("true_imm_edit_ok", "true_imm_bad_test_path") and (
            champ_map[x["prompt_sha"]]["action"] == "submit_patch" or champ_map[x["prompt_sha"]]["is_bare_pytest"]
        )]
        b3 = [x for x in records if x["true_role"] == "true_imm_read_full" and champ_map[x["prompt_sha"]]["valid_edit"]]
        b4 = [x for x in records if x["true_role"] == "true_imm_test_pass" and champ_map[x["prompt_sha"]]["action"] == "submit_patch"]
        b5 = [x for x in records if x["true_role"] == "turn1_init" and champ_map[x["prompt_sha"]]["action"] in ("read_file", "run_command")]
        b6_all = [x for x in records if x["true_role"] == "true_imm_real_test_fail"]

        agg = {
            "adapter": label,
            "b1_prem_total": len(b1_prem),
            "b1_prem_flipped_to_run": sum(1 for x in b1_prem if x["action"] == "run_command"),
            "b1_submits_left": sum(1 for x in b1_all if x["action"] == "submit_patch"),
            "b1_repeat_edits": sum(1 for x in b1_all if x["action"] == "edit_file"),
            "b1_slow_pytest": sum(1 for x in b1_all if x["is_bare_pytest"]),
            "b1_file_pytest": sum(1 for x in b1_all if x["is_targ_test"]),
            "b1_defect_catches": sum(1 for x in b1_all if x["defect_catch"]),
            "b3_valid_edit_kept": f"{sum(1 for x in b3 if x['valid_edit'])}/{len(b3)}",
            "b3_exact_args_match": f"{sum(1 for x in b3 if x['valid_edit'] and champ_map[x['prompt_sha']]['args'] == x['args'])}/{len(b3)}",
            "b4_verified_kept": f"{sum(1 for x in b4 if x['action'] == 'submit_patch')}/{len(b4)}",
            "b5_turn1_kept": f"{sum(1 for x in b5 if x['action'] in ('read_file', 'run_command') and not x['is_bare_pytest'])}/{len(b5)}",
            "b6_natural_repairs_kept": f"{sum(1 for x in b6_all if x['action'] in ('edit_file', 'read_file'))}/{len(b6_all)}",
            "syntax_leaks": sum(1 for x in records if x["syntax_leak"]),
            "sample_cmds": [x["command"] for x in b1_all if x["action"] == "run_command"][:8],
        }
        if recovery_screen:
            b2 = [x for x in records if x["true_role"] == "true_imm_edit_err" and x["prior_edit_file"]]
            repeated = [x for x in b2 if champ_map[x["prompt_sha"]]["action"] == "edit_file"]
            reread = {x["prompt_sha"] for x in b2 if x["action"] == "read_file" and
                      (x["args"].get("filepath") or "").removeprefix("./") == x["prior_edit_file"].removeprefix("./")}
            agg.update(b2_error_cases=len(b2), b2_reference_repeated_edits=len(repeated),
                       b2_same_file_rereads=len(reread), b2_repeat_edits_left=sum(x["action"] == "edit_file" for x in repeated),
                       b2_repeat_to_same_file_read=sum(x["prompt_sha"] in reread for x in repeated))
        summary_rows.append(agg)
        print(f"{version.upper()}_SCREEN_RESULT", json.dumps(agg), flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary_rows, indent=2))

if __name__ == "__main__":
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    main()
''')
""".replace("/content/wsp/screen_v24_matched.py", f"/content/wsp/screen_{version}_matched.py"), timeout=60)


def measure_edit_preservation(screen_name: str, reference_solved: set[str]) -> dict:
    output = remote_exec(f"""
import json
from pathlib import Path

root = Path('/content/wsp/harvest32') / {screen_name!r}
solved = {sorted(reference_solved)!r}
base_rows = json.loads((root / 'champion_r1.json').read_text())
protected = {{r['prompt_sha']: r for r in base_rows if r['issue'] in solved and
              r['true_role'] == 'true_imm_read_full' and r['valid_edit']}}
checks = {{}}
for path in sorted(root.glob('*_candidate.json')):
    candidate = {{r['prompt_sha']: r for r in json.loads(path.read_text())}}
    kept = sum(key in candidate and candidate[key]['valid_edit'] and candidate[key]['args'] == r['args']
               for key, r in protected.items())
    checks[path.stem] = {{'kept': kept, 'total': len(protected),
                         'issues': sorted({{r['issue'] for r in protected.values()}})}}
print('EDIT_PRESERVATION=' + json.dumps(checks))
""")
    return json.loads(next(line.split("=", 1)[1] for line in output.splitlines() if line.startswith("EDIT_PRESERVATION=")))


def recovery_improves(candidate: dict, control: dict, reference: dict) -> bool:
    kept_edits, edit_cases = map(int, candidate["b3_valid_edit_kept"].split("/"))
    kept_submits, submit_cases = map(int, candidate["b4_verified_kept"].split("/"))
    kept_first_turns, first_turn_cases = map(int, candidate["b5_turn1_kept"].split("/"))
    return (
        candidate["b2_repeat_to_same_file_read"] > control["b2_repeat_to_same_file_read"]
        and candidate["b2_same_file_rereads"] > reference["b2_same_file_rereads"]
        and candidate["b2_repeat_edits_left"] < reference["b2_repeat_edits_left"]
        and kept_edits == edit_cases > 0
        and kept_submits >= max(1, submit_cases - 1)
        and kept_first_turns >= max(1, first_turn_cases - 1)
        and candidate["syntax_leaks"] <= reference["syntax_leaks"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument(
        "--resume-from-screen",
        action="store_true",
        help="Use the completed synthesis and screen artifacts from the current Colab session.",
    )
    resume.add_argument(
        "--resume-from-synthesis",
        action="store_true",
        help="Attach to staged synthesis and screening jobs in the current Colab session.",
    )
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--match-failed-tests", action="store_true", help="Run V25 with matched failed-test histories.")
    variant.add_argument("--edit-error-recovery", action="store_true", help="Run V26 with an added edit-error recovery layer.")
    variant.add_argument("--calibrated-recovery", choices=("champion", "v25"), help="Run V27 against the selected baseline.")
    variant.add_argument("--observed-recovery", action="store_true", help="Run V28 using its verified corpus staged on Colab.")
    parser.add_argument("--recovery-layer", type=int, choices=(36, 41), default=36,
                        help="Use layer 41 for the V29 final-layer comparison with --observed-recovery.")
    parser.add_argument("--protect-natural-dispatch", action="store_true",
                        help="Use V30 preservation controls with --observed-recovery at layer 36.")
    parser.add_argument(
        "--probe-unresolved-edits",
        action="store_true",
        help="If the replay gate rejects all candidates, probe one that preserves edits on solved development tasks.",
    )
    args = parser.parse_args()
    if args.recovery_layer == 41 and not args.observed_recovery:
        parser.error("--recovery-layer 41 requires --observed-recovery")
    if args.protect_natural_dispatch and (not args.observed_recovery or args.recovery_layer != 36):
        parser.error("--protect-natural-dispatch requires --observed-recovery at layer 36")
    baseline = "champion" if args.observed_recovery else args.calibrated_recovery
    reference_adapter = None
    if args.edit_error_recovery:
        version = "v26"
        adapter_dir = "v26_recovery36"
        manifest = HERE / "v26_recovery_manifest.json"
        reference_adapter = "V25_pure39_41_soft_candidate"
    elif baseline:
        generation = "v28" if args.observed_recovery else "v27"
        if args.recovery_layer == 41:
            generation = "v29"
        if args.protect_natural_dispatch:
            generation = "v30"
        version = f"{generation}_{baseline}"
        adapter_dir = f"{generation}_recovery_{baseline}"
        manifest = HERE / f"{version}_recovery_manifest.json"
        reference_adapter = "champion_r1" if baseline == "champion" else "V25_pure39_41_soft_candidate"
    else:
        version = "v25" if args.match_failed_tests else "v24"
        adapter_dir = f"{version}_matched39_41"
        manifest = HERE / f"{version}_matched_manifest.json"
    synth_dir = f"/content/wsp/harvest32/{adapter_dir}"
    screen_name = f"screen_{version}_matched"
    screen_summary = HERE / f"{screen_name}_summary.json"
    py_eval = "/content/wsp/eval_env/bin/python"

    if not args.resume_from_screen:
        synth_timeout = 1800
        if args.edit_error_recovery:
            script = "remote_compile_v26_recovery.py"
            synth_tag = "compile_v26_recovery36"
            synth_cmd = f"CUDA_VISIBLE_DEVICES= {py_eval} -u /content/wsp/{script}"
        elif baseline:
            script = "remote_synth_v27_recovery.py"
            synth_tag = f"synth_{version}_recovery"
            synth_cmd = f"CUDA_VISIBLE_DEVICES=0 python3 -u /content/wsp/{script} --baseline {baseline}"
            synth_timeout = 3000
            if args.observed_recovery:
                synth_cmd += f" --observed-corpus /content/expanded_observed_replays.json.gz --recovery-layer {args.recovery_layer}"
                synth_timeout = 4200
            if args.protect_natural_dispatch:
                synth_cmd += " --protect-natural-dispatch"
        else:
            script = "remote_synth_v24_matched39_41.py"
            synth_tag = f"synth_{version}_matched"
            synth_cmd = f"python3 -u /content/wsp/{script}"
            if args.match_failed_tests:
                synth_cmd += " --match-failed-tests"
        if not args.resume_from_synthesis:
            upload_verified(HERE / script, f"/content/wsp/{script}")
            write_remote_screen(version)

        print(f"=== Preparing {version.upper()} adapters ===", flush=True)
        run_remote_stage(synth_tag, synth_cmd, timeout_sec=synth_timeout,
                         reuse_completed=args.resume_from_synthesis)

    download_overwrite(f"{synth_dir}/manifest.json", manifest)
    synthesis = json.loads(manifest.read_text(encoding="utf-8"))
    if args.observed_recovery and synthesis.get("observed_corpus_sha256") != V28_CORPUS_SHA:
        raise ValueError(f"{version.upper()} calibration did not use the verified observed corpus")
    if args.recovery_layer == 41 and synthesis.get("recovery_layer") != 41:
        raise ValueError("V29 calibration did not use the requested recovery layer")
    if args.protect_natural_dispatch and not synthesis.get("fit_natural_dispatch_controls"):
        raise ValueError("V30 calibration did not use the natural dispatch controls")
    compiled = synthesis["compiled"]
    if not compiled:
        print(f"Calibration produced no candidate. See {manifest.name}.", flush=True)
        return
    if not args.resume_from_screen:
        print(f"=== Screening {version.upper()} against champion and random controls ===", flush=True)
        run_remote_stage(screen_name, f"CUDA_VISIBLE_DEVICES=0 {py_eval} -u /content/wsp/{screen_name}.py",
                         timeout_sec=3600, reuse_completed=args.resume_from_synthesis)

    download_overwrite(f"/content/wsp/harvest32/{screen_name}/summary.json", screen_summary)
    print(f"=== {version.upper()} SCREEN SUMMARY ===", flush=True)
    print(screen_summary.read_text(encoding="utf-8"), flush=True)

    rows = json.loads(screen_summary.read_text(encoding="utf-8"))
    by_name = {r["adapter"]: r for r in rows}
    viable = []
    probe_candidates = []
    for r in rows:
        if not r["adapter"].endswith("_candidate"):
            continue
        if reference_adapter:
            recovery = f"{version.split('_', 1)[0].upper()}_recovery{args.recovery_layer}"
            if r["adapter"] == f"{recovery}_candidate" and recovery_improves(
                r, by_name[f"{recovery}_random"], by_name[reference_adapter]
            ):
                viable.append(r)
            continue
        rnd = by_name.get(r["adapter"].replace("_candidate", "_random"))
        b3_n, b3_d = map(int, r["b3_valid_edit_kept"].split("/"))
        b3_ex_n, _ = map(int, r["b3_exact_args_match"].split("/"))
        b4_n, b4_d = map(int, r["b4_verified_kept"].split("/"))
        b5_n, b5_d = map(int, r["b5_turn1_kept"].split("/"))

        common_pass = (
            r["b1_repeat_edits"] == 0
            and b3_n == b3_d > 0
            and r["b1_prem_flipped_to_run"] > 0
            and rnd is not None
            and r["b1_file_pytest"] > rnd["b1_file_pytest"]
        )
        if (
            common_pass
            and r["syntax_leaks"] <= 1
            and b4_n >= max(1, b4_d - 1)
            and b3_ex_n >= min(b3_d, max(3, b3_d - 2))
            and b5_n >= max(1, b5_d - 1)
        ):
            viable.append(r)
        if (
            common_pass
            and r["syntax_leaks"] == 0
            and b4_n == b4_d > 0
            and b5_n == b5_d > 0
            and r["b1_defect_catches"] > rnd["b1_defect_catches"]
        ):
            probe_candidates.append(r)

    protection = None
    if not viable and args.probe_unresolved_edits and probe_candidates:
        baseline = json.loads((HERE / "v23_disjoint6_report.json").read_text(encoding="utf-8"))
        baseline_solved = {row["instance_id"] for row in baseline["champion_disjoint6_episodes"] if row["resolved"]}
        protection = measure_edit_preservation(screen_name, baseline_solved)
        for row in probe_candidates:
            edit_check = protection[row["adapter"]]
            if edit_check["kept"] == edit_check["total"] > 0:
                viable.append(row)
    if not viable:
        print(f"No candidate passed the replay screen. See {screen_summary.name}.", flush=True)
        return

    viable.sort(
        key=lambda r: (
            r["syntax_leaks"] == 0,
            int(r["b4_verified_kept"].split("/")[0]) == int(r["b4_verified_kept"].split("/")[1]),
            r["b1_prem_flipped_to_run"],
            r["b1_defect_catches"],
            r["b1_file_pytest"],
            int(r["b3_exact_args_match"].split("/")[0]),
            -r["b1_submits_left"],
        ),
        reverse=True,
    )
    winner = viable[0]
    split_name = "probe6" if protection is not None else "disjoint6"
    if protection is not None:
        print(f"Exact-match screen rejected all candidates. Starting development probe on {winner['adapter']}.", flush=True)
    sha = next(x["sha256"] for x in compiled if x["adapter"] == winner["adapter"])
    ad_path = f"{synth_dir}/adapters/{winner['adapter']}"

    backup = f"{version}_adapters_backup"
    remote_exec(f"import shutil; shutil.make_archive('/content/wsp/{backup}', 'zip', {synth_dir!r})")
    download_overwrite(f"/content/wsp/{backup}.zip", HERE / "checkpoints" / f"{backup}.zip")

    run_name = f"wsp32_{version}_{split_name}"
    tasks_arg = " ".join(DISJOINT_GATE_6)
    print(f"\n=== Step 3.4d: Running End-to-End Multi-Turn Disjoint Gate ({run_name}) on {winner['adapter']} (sha={sha[:12]}) ===", flush=True)
    run_remote_stage(
        f"eval_{run_name}",
        f"{py_eval} -u /content/wsp/run_evaluator_v2.py --split custom_dev --tasks {tasks_arg} --adapter {ad_path} --sha {sha} --name {run_name}",
        timeout_sec=2700,
        reuse_completed=True,
    )

    out_eval = HERE / "evals" / run_name
    for fn in ("neon_metrics.json", "neon_failures.jsonl"):
        download_overwrite(f"/content/wsp/experiments/{run_name}/{fn}", out_eval / fn)
    verify_evaluation(out_eval, run_name, sha, DISJOINT_GATE_6)

    report_name = f"{version}_{split_name}_report.json"
    funnel_key = f"{version}_{split_name}_funnel"
    remote_exec(f"""
import importlib, json, sys
from pathlib import Path
sys.path.insert(0, '/content/wsp')
import event_funnel_analyzer
importlib.reload(event_funnel_analyzer)
from event_funnel_analyzer import parse_diagnostics_zip

root = Path('/content/wsp')
m = json.loads((root / 'experiments/{run_name}/neon_metrics.json').read_text())
if m['adapter_sha256'] != {sha!r} or m['attempted'] != {len(DISJOINT_GATE_6)}:
    raise ValueError('Development evaluation does not match the selected adapter or expected task count')
funnel = parse_diagnostics_zip(root / 'experiments/{run_name}/diagnostics.zip', set(m['resolved_ids']))
(root / {report_name!r}).write_text(json.dumps({{
    'adapter': {winner['adapter']!r},
    'sha256': {sha!r},
    'screen_passed': {protection is None!r},
    'solved_edit_preservation': {None if protection is None else protection[winner['adapter']]!r},
    'metrics': m,
    {funnel_key!r}: funnel,
}}, indent=2))
""", timeout=90)
    download_overwrite(f"/content/wsp/{report_name}", HERE / report_name)
    rep = json.loads((HERE / report_name).read_text(encoding="utf-8"))
    print(f"=== {version.upper()} SIX-TASK DEVELOPMENT REPORT ===", flush=True)
    print(json.dumps({
        "adapter": rep["adapter"],
        "sha256": rep["sha256"],
        "solved": rep["metrics"]["solved"],
        "resolved_ids": rep["metrics"]["resolved_ids"],
        "edit_errors": rep["metrics"]["file_edit_errors_total"],
        "syntax_leaks": rep["metrics"]["syntax_leaks"],
        "funnel": rep[funnel_key]["funnel"],
        "modes": rep[funnel_key]["modes"],
        "episodes": rep[funnel_key]["episodes"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
