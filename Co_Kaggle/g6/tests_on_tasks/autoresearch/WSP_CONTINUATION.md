# Adapter weight-space programming toward 7/15

Start from `iter_04` (best QUICK_15 score 5/15). Test whether a small FFN weight edit makes Gemma check the public API it just changed before submitting. On `rich_3052`, for example, the agent edited the constructor while the public `Prompt.ask(...)` call still failed. Keep the base model, agent and evaluator frozen. [Run ledger](results.tsv)

## Runbook for the next attempt

Aim to retain the Colab champion’s five passes, recover `rich_3518`, and add one more solve. The two best Colab repeats both passed `requests_7315`, `rich_4077`, `rich_3882`, `rich_3905`, and `rich_3454`.

1. **Check the evidence on CPU.** Start from the `iter_04` champion weights. Record the five solved IDs from the best frozen Colab repeat. On `rich_3518`, both archived patches pass the original table suite. The one-test regression and the table suite with the published tests pass with the Kaggle champion and fail with V25. The passing trace received the column creation line inside `add_row()` before editing. V25 edited the constructor without receiving that line. Use `rich_3718` to diagnose what the agent did after the panel test failed. Keep these benchmark patches, tests, and traces for diagnosis and scoring. [Champion comparisons](runs/wsp_32/champion_reproducibility_and_funnel.json) · [CPU patch comparison](runs/wsp_32/evals/v46_corrected_repair/rich3518_cpu.json)
2. **Fit one targeted weight edit.** Use separate development snapshots outside `QUICK_30` and the reserved holdout. Target one behavior first. After a failing assertion, make a relevant corrective edit, rerun the same test, and submit a passing patch. Use `rich_3454` as a benchmark preservation check. [V32 calibration](runs/wsp_32/v32_measured_repair_manifest.json)
3. **Screen complete trajectories before scoring.** Compare the candidate with the champion and a norm-matched random control on full-context development inputs. Advance only when the candidate completes the repair loop and preserves successful edits and verified submissions on separate cases. Check that the original failing pytest command passes after a source edit with the tests unchanged, then confirm submission and grader success. V35 sampled more positions before tool selection in the same layer 41 `mlp.down_proj` experiment. It produced valid repair calls on three of four target inputs and changed five of 29 control responses before the tool-call marker. The random edit produced one repair call, and the unchanged champion produced zero in both runs. V35 failed the control screen. [Repair analyzer](runs/wsp_32/event_funnel_analyzer.py) · [V35 native screen](runs/wsp_32/v35_focused_screen_summary.json)
4. **Score and confirm.** Run the frozen `QUICK_15` evaluator once and record retained, lost, and new solves against the Colab champion. At 7/15 or better, archive the adapter immediately. Repeat `QUICK_15` with the same SHA to check that at least seven of the same tasks pass again, then confirm that SHA on `QUICK_30` and report the original and additional 15 separately. [Archive rules](program.md) · [Evaluation runner](runs/wsp_32/run_step5_and_step6.py)
5. **Conserve quota.** On a fresh Colab runtime, verify that the evaluator's Python can create a task virtual environment with pip before starting vLLM. Save each completed result and release the runtime when the run finishes or the work is paused. [Colab evaluator setup](runs/wsp_31/prepare_evaluator.py)

Check what pytest returned before choosing a weight edit. Five of 14 failed-test development replays reached the output cap without a traceback or failing test name. V25 received an assertion on `rich_3718` and next called `submit_patch`. A local replay reproduced two existing panel test regressions and two grader failures with that patch. On `rich_4076` V25 tested syntax rendering. The linked issue describes a trailing-newline bug in `Text.from_ansi()`. With Pygments 2.21.0, the same six syntax tests failed before and after the V25 patch. The published ANSI regression failed with V25 and passed with the reference fix. Prioritize `rich_3718` for repair after a visible failure. [Failure visibility audit](runs/wsp_32/v36_failure_visibility.json) · [Newline issue](https://github.com/Textualize/rich/issues/3577)

On `rich_3718`, the same 13 panel tests fail once on the base snapshot and four times after either archived patch. Adding the reference fix on top of V25 still leaves all four failures. With the title-style overwrite removed, the reference fix passes all 13. Require a development trajectory to correct regressions it introduced and rerun the same tests before submitting. [Panel test comparison](runs/wsp_32/evals/v46_corrected_repair/rich3718_panel_ablation.json)

Only one previously audited development snapshot combines a visible traceback with immediate submission. V36 ran the unchanged champion on five fresh snapshots and saved 59 matched tool decisions. It found zero observed decisions after a failed test and two submissions immediately after a successful edit. [Replay audit tool](runs/wsp_32/audit_replay_failure_evidence.py) · [V36 discovery results](runs/wsp_32/evals/v36_visible_failure_discovery/failure_discovery_summary.json)

V37 reconstructed exact source edits from four development replays. A compile check exposed invalid syntax on `fastapi_14794`. Compilation with syntax warnings treated as errors caught an always-true assertion on `fastapi_14479`. `rich_3061` compiled and still dropped styling on spaces introduced by tab expansion. Use the behavior specified in the issue to choose and execute the check. The `requests_7433` edit passed the published development regression locally. Its Colab grading discrepancy remains unresolved. [V37 CPU checks and replay hashes](runs/wsp_32/v37_pre_submit_cpu_checks.json)

V38 replayed the frozen champion twice with the original input, a real diagnostic from the executed check, and the same command with only its exit status. Two original submissions reproduced. The diagnostic moved `fastapi_14479` to an edit with stale `old_string` text. The evaluator's matcher found zero occurrences. `rich_3061` still submitted after receiving the style assertion. For the next repair screen, measure whether the model reads the current source after a failed replacement and reruns the failing check after a viable edit. Count source localization and successful repair separately. [Native replay results](runs/wsp_32/evals/v38_pre_submit_feedback/native_summary.json) · [Generated edit checks](runs/wsp_32/evals/v38_pre_submit_feedback/generated_edit_checks.json)

V39 supplied current source slices for the same three development defects. Both FastAPI proposals still failed to match their returned slices, and `rich_3061` still submitted. No replay repaired the defect. In 13 archived edits after same-file reads, the one successful replacement matched the returned text and all 12 failed replacements used text absent from the returned slice. Supplying the exact `old_string` for the V38 `fastapi_14479` proposal made its compile check pass. The replacement still failed all four published tests on the expected error message. Measure whether a candidate selects current source text and produces a replacement that passes the issue's behavior check. [V39 repair checks](runs/wsp_32/evals/v39_reread/repair_checks.json) · [Archived edit audit](runs/wsp_32/evals/v39_reread/archived_edit_error_audit.json) · [CPU retargeting check](runs/wsp_32/evals/v39_reread/fastapi_retargeting_ablation.json)

V40 added 2.0 to layer 41's global attention logits for the current `read_file` content at the first token where the current and stale `old_string` differed. The current-source token gained relative to both the champion and an equal-length earlier window in all four development cases. It moved to first choice from a baseline tie on `rich_4006`. The successful `rich_3480` control retained its first choice, and the zero-bias logits were identical to the champion. The experiment supplied the call and its common argument prefix. It measured one token per case and left the weights untouched. For a layer 41 `q_proj` WSP candidate, measure whether an all-token adapter reproduces that source preference on separate snapshots. Require exact generated replacement text and a passing behavior check before scoring. [V40 measurements](runs/wsp_32/evals/v40_source_attention/summary.json)

V41 programmed a rank-one layer 41 `q_proj` adapter with 128 input columns and preserved the five champion LoRA tensor pairs. Its query perturbation was 5.1–6.9% on the four fitting targets. On the two separate stale-copy snapshots, its current-token margin moved by +0.125 on `requests_7328` and −0.125 on `requests_7433`. The champion and norm-matched random edit had equal margins in both cases. The candidate recovered neither stale choice and preserved all four successful-edit control tokens. It failed the development gate. [V41 measurements](runs/wsp_32/evals/v41_query_projection/summary.json)

V42 tested the direct layer 41 attention boost during greedy generation from full development tool histories. It produced zero applicable repairs across three broken cases. `fastapi_14794` reached the 1,024-token diagnostic cap in all three arms. `fastapi_14479` produced the same stale `old_string` in all three arms. On `rich_3061` both the champion and current-source arms submitted despite the visible assertion. On the `requests_6589` control, the champion produced a matching edit and the current-source arm reached the cap before completing its edit. The completion log confirms all 15 calls. The local checkpoint holds 14 raw calls because the last control finished at the collection deadline. The replay now retains its checkpoint after writing the final report. [Matcher results](runs/wsp_32/evals/v42_full_edit_attention/repair_checks.json) · [Completion log](runs/wsp_32/evals/v42_full_edit_attention/completion_log.json)

The V42 CPU archive audit found 19 eligible development episodes across 17 snapshots in 35 archives. Three episodes passed their graders, and none completed a source repair followed by a passing rerun of the same pytest command and submission. Collect actual successful development repair trajectories before fitting a weight edit for that sequence. [Archived repair-loop audit](runs/wsp_32/evals/v42_full_edit_attention/archived_repair_loop_audit.json)

V43 reconstructed five model-produced source edits and ran a focused pytest command on each. After applying source-only reference repairs through the evaluator's edit matcher, the identical commands passed all 26 tests. The scripted paths use three fitting snapshots and two separate validation snapshots, with 9–37 tool calls including the original histories. The Requests regression exposed a source syntax error during conftest import with pytest exit 4. The archive analyzer now recognizes this evidence when the traceback points to edited source. The updated audit still finds zero spontaneous repair loops in the 19 archived episodes. Use the V43 failure, edit, rerun, and submit states to fit a candidate, then require the model to generate and complete the sequence on separate snapshots. [V43 validation](runs/wsp_32/evals/v43_verified_repairs/summary.json)

V44 programmed a 128-column rank-one edit in layer 35 `mlp.down_proj`. It lowered the `submit_patch` logit by 1.375 and 1.0 on the two held-out failures, compared with 0.125 on each for the norm-matched random edit. The champion already selected `read_file` at both supplied tool boundaries, and the candidate preserved the highest-logit tool on all 12 controls. It missed the screen's recovery criterion. The forced token boundary leaves open whether the submission suppression changes the agent's free-running repair behavior. [V44 measurements](runs/wsp_32/evals/v44_verified_repair/summary.json)

V45 let the champion, V44, and matched random adapter act on the two held-out failures using separate copies of the same source. All six trajectories ended without a successful source edit or a passing test. All three arms also submitted on the archived premature-submit control. The replay initially blocked 16 source searches across the six trajectories and stopped the two Rich adapter arms while context remained. The driver now supports the observed `grep` and `sed` reads, uses the remaining context, and excludes actions decoded after the four-minute limit. These fixes passed CPU checks. With the exact old source supplied on Requests, one unchanged champion replacement passed the same pytest command. V44's unchanged replacement reproduced the syntax error. [V45 comparison](runs/wsp_32/evals/v45_native_repair/comparison.json) · [Requests retargeting check](runs/wsp_32/evals/v45_native_repair/requests_retargeting.json)

V46 repeated the comparison with the corrected driver. The champion and V44 verified zero repairs, and the random control verified one on `rich_3675`. V44 and random applied the same first edit. V44 kept failing the same assertion, while random changed the condition after each new assertion, passed the original pytest command, and submitted. Reapplying its four observed edits passed all 92 runnable console tests on CPU, with seven skips. V44 stays out of QUICK_15. The replay inputs pair the successful and failed development trajectories using the observed tool arguments and responses. [V46 comparison](runs/wsp_32/evals/v46_corrected_repair/comparison.json) · [Full console tests](runs/wsp_32/evals/v46_corrected_repair/rich_random_repair_validation.json) · [Trajectory inputs](runs/wsp_32/evals/v46_corrected_repair/rich3675_verified_trajectories.json.gz)

V47 built a pre-edit source-localization screen from three incomplete development histories. Each history keeps its original state and adds two equal-width read variants from the verified snapshot. One read exposes the missed region, and the other repeats earlier source. The fixture includes six preservation cases and one case that already saw the relevant line. The evaluator's matcher reproduced the four archived first-edit outcomes. Three edits applied, and two introduced syntax errors. All four focused checks failed on the base snapshot and passed with the published source patch. All three accepted model edits failed their focused checks. The next native run uses the frozen champion to generate one action per fixture row, then measures edit matching, source location, and the issue-specific regression separately. [V47 evidence and replay inputs](runs/wsp_32/evals/v47_localization/summary.json) · [Check calibration](runs/wsp_32/evals/v47_localization/check_calibration.json) · [Replay driver](runs/wsp_32/score_v47_localization.py)

The score audit matched 42 archived result and failure-manifest pairs to the frozen QUICK_15. A single run has passed at most five tasks, and six distinct tasks have passed across all 42 runs. Four Kaggle runs passed `rich_3518`. Three saw the exact column creation line before the first table edit. The fourth located and read the preceding part of `add_row` and fixed that path. Treat locating the affected method and using the current code as separate behaviors. Keep these benchmark traces for diagnosis. [Frozen score audit](runs/wsp_32/evals/v47_localization/frozen_score_audit.json) · [Rich trace audit](runs/wsp_32/evals/v47_localization/rich3518_archive_comparison.json)

Two development snapshots provide additional style repair cases. On `rich_3296`, the agent changed generic padding and passed the padding tests. The syntax background check still failed with the correct source fix layered on top. Removing the earlier padding edit let all six checks pass. On `rich_3130`, the three table checks passed after an edit to table handling with the earlier shared text edit still applied, so the replay must tolerate valid repairs that keep a prior edit. Both snapshots are outside QUICK_30 and the reserved holdout. [Development style checks](runs/wsp_32/evals/v47_localization/rich_development_style_checks.json)

V48 stages one rank-one edit in layer 35 `mlp.down_proj`. The fit compares the first changed code token of verified repairs with a token from the superseded code. It uses four development snapshots, including the successful native V46 repair. A separate Requests probe and six preservation cases determine whether to run the full three-arm replay. The native replay uses `rich_3296` and `rich_3130` as held-out cases. On CPU, bounded edits reproduced both repairs and passed the original test commands without changing either test file. [Fixture verification](runs/wsp_32/evals/v48_repair/fixture_validation.json) · [V48 experiment](runs/wsp_32/run_v48_edit_experiment.py)

## Find the weights

1. **Pair decisions.** On development tasks outside QUICK_30, match unchecked completion with a useful check at the same repair phase. Include verified patches where submitting is correct. Split by repository snapshot. Reproduce the champion's action on the exact input. Use distinct aligned histories or continuation windows to measure a contrast. Identical prefixes give identical pre-branch states.
2. **Harvest once per prefix.** With the champion active, hook all 42 FFNs. Cache per-issue means of the gated input `h` to `down_proj` and its raw output over matched windows. Reuse these summaries to rank columns offline. Each edited replay still requires a forward pass.
3. **Rank columns.** Adapt Experiment 8's signed contribution score. Per layer, let `u` be the normalized mean unchecked-minus-useful difference in raw FFN output, and `dh` the corresponding mean input difference. Give issues equal weight. Score column `j` by `dh[j] * (u @ W_eff[:, j])`, where `W_eff` includes the dequantized base projection and champion update. Derive directions and masks on discovery folds. Shortlist layers whose selected columns also score positively on omitted snapshot groups. [Experiment 8 search code](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/runs/p50c/tool_calls.jsonl)

## Edit and test

Start with two shortlisted layers. In each, test the strongest column alone and up to 16 positive-scoring columns together at gain 0.25. These four proposed candidates share a baseline. For each binary column mask, program one extra LoRA slot.

```text
A_new = mask * (u @ W_eff)
B_new = -gain * u
```

Copy the champion into the first slot. Set `r=2` and `lora_alpha=2` so scaling is one. Add an explicit-factor path to the compiler because its current normalization and orthogonalization can change the edit. Reload the saved factors and verify their write on recorded inputs. [Compiler](recipe.py) · [Evaluated rank-2 adapter](runs/iter_08/neon_metrics.json)

Compare with a zero-padded champion and a norm-matched random edit. Execute the generated check. If valid submissions regress, refine **A** for selectivity. If the tool is appropriate but its arguments are useless, test **B** at argument-generation positions. If only a token-local hook helps, test all-token application with a fresh KV cache before compiling. Drop directions that perform like the random control.

**Promotion.** Freeze the finalist and grade fresh candidate and control runs on held-out issues. Look for a relevant check that exposes a defect, a subsequent repair and a passing patch. On QUICK_15, record both new solves and lost solves. At 7/15 or better, archive the adapter and confirm the same SHA on QUICK_30, reporting the original and additional 15 separately. [Archive procedure](program.md)

For implementation, see [GeGLU hook code](colab_run_harvest.py) · [Colab setup](COLAB_WORKFLOW.md).

---

## Target tasks & forensic guardrails (`5/15 -> 7+/15`)

- **Archived Kaggle champion (`5/15` in `iter_04`).** `rich_4077`, `rich_3882`, `rich_3905`, `rich_3518`, and `rich_3454`. Use the Colab passes listed in the runbook to check preservation on Colab. [Champion comparisons](runs/wsp_32/champion_reproducibility_and_funnel.json)
- **Primary conversion targets (need `+2` solves from these 4 near-misses):**
  1. **`rich_3052` (`rich/prompt.py`):** Champion patches `PromptBase.__init__`, `check_choice`, and `process_response`, but forgets to forward `case_sensitive: bool = True` in the public `@classmethod def ask(...)` wrapper (`line 115`) and calls `submit_patch` at 40s without testing. Running `pytest tests/test_prompt.py` (`0.08s`) immediately fails with `TypeError: PromptBase.ask() got an unexpected keyword argument 'case_sensitive'`.
  2. **`rich_3934` (`rich/live_render.py` / `rich/live.py`):** Champion edits `rich/live.py` (or `LiveRender.__rich_console__` in `rich/live_render.py`) and calls `submit_patch` at 38s without running `pytest tests/test_live.py`.
  3. **`rich_3718` (`rich/panel.py`):** Issue statement notes *"This really just reverts the change in 7a38204"*. Champion guesses `title_text.style = self.style` in 3 calls (`28s`) and calls `submit_patch` without running `git show 7a38204` or `pytest tests/test_panel.py`.
  4. **`fastapi_14258` (`fastapi/routing.py`):** Champion writes the exact required check (`if router is self: raise FastAPIError(...)`), but `APIRouter.include_router` has a 140-line signature (`lines 1258–1400`); after `read_file(1250, 1300)`, it pastes the check inside the parameter list at `line 1265` (`SyntaxError`) and submits without running `pytest` or reading `1300–1410`.
- **Benchmark harness caveat on `requests_7205` & `requests_7315` (`src/` layout shadowing):**
  - Unlike `rich/` and `fastapi/` (flat workspace root), `psf/requests` uses `./src/requests/` without `pythonpath = src` in `pytest.ini`. Under `sandbox='subprocess'`, bare `pytest` imports Kaggle's pre-installed `/usr/local/lib/python3.12/site-packages/requests` (`2.32.3`) instead of `./src/requests/`, causing even 100% ground-truth patches to `src/requests/utils.py` (`requests_7205`) and `src/requests/adapters.py` (`requests_7315`) to execute unpatched code.
  - **Rule:** Do not use bare `pytest` pass/fail on `requests_*` as the primary selector for weight edits (or use `PYTHONPATH=src pytest` when replaying `requests_*` checks); prioritize flipping `rich_3052`, `rich_3934`, `rich_3718`, `fastapi_14258`, `rich_4075`, and `rich_4076`.

---

## Mandatory harvesting & architecture settings

1. **Left-truncation with `max_length = 4096` (update `colab_run_harvest.py` from `1024 -> 4096`):**
   - Multi-turn repair trajectories reach `2,000–3,800` tokens before the post-edit decision turn. Always set:
     ```python
     tokenizer.truncation_side = "left"
     enc = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=4096)
     ```
   - `max_length=1024` truncates away earlier turns showing whether `pytest` was already run; right-truncation drops the latest `edit_file` diff and `<|thought>` trigger token.
2. **Gemma 4 E4B global vs. sliding-window layer selection:**
   - Only **7 of 42 layers** in Gemma 4 E4B use global full attention (`[5, 11, 17, 23, 29, 35, 41]`, `o_proj.d_in = 4096`). The remaining 35 layers use `sliding_window = 512` (`o_proj.d_in = 2048`) and cannot see across a long `edit_file` diff + thought block to know whether tests already ran.
   - While hooking all 42 FFNs (`down_proj`: `d_in = 10240, d_out = 2560`), prioritize shortlisting candidate FFN layers **at or immediately downstream of global attention blocks** (`[17..41]`, especially around global hubs `23, 29, 35` and champion layers `[29, 31, 34, 37, 38]`).
3. **Exact `W_eff` reconstruction on champion layers:**
   - Warm up the INT4 model once so `compressed_tensors` materializes the dequantized base weights `W_base` (`shape [2560, 10240]`).
   - On champion layers `[29, 31, 34, 37, 38]`, form the exact effective matrix before scoring columns:
     ```python
     W_eff = W_base.float() + (B_champ.float() @ A_champ.float())  # lora_alpha / r = 1.0
     ```
   - On non-champion layers, `W_eff = W_base.float()`.
4. **Two matched continuation windows to harvest per decision pair:**
   - **Window W1 (Thought-start commitment, `<|turn>model\n<|thought>\n` + first 8 thought tokens):** Where the model decides between planning a verification check vs. declaring completion.
   - **Window W2 (Tool-call dispatch & arguments, `<thought|><|tool_call>call:`):** Where the model selects `run_command` vs. `submit_patch` and writes `{"command": "pytest ..."}`.

---

## Additional necessary experiments & controls

### Experiment A — Signed response & asymmetric selectivity check (preventing verified-submit reversal)
With `A_new = mask * (u @ W_eff)` and `B_new = -gain * u`, the rank-1 update writes:
$$\Delta y(h) = B_{\text{new}}(A_{\text{new}} h) = -\text{gain} \cdot u \, (A_{\text{new}} h)$$
Because this projection is linear in $h$, if the scalar activation $s(h) = A_{\text{new}} h$ is positive on `unchecked_after_edit` states ($s(h) > 0$, pushing along $-u$ toward verification) but flips **negative** on `verified_ready_to_submit` or `mid_edit_code` states ($s(h) < 0$), the edit will reverse direction and push verified or mid-edit states *toward* premature completion or `FileEditError` loops (the failure mode seen in `iter_05..14` and `iter_25`).

- **Diagnostic gate before full evaluation:** Measure the distribution of $s(h) = A_{\text{new}} h$ across three held-out state sets:
  1. $H_{\text{unchecked}}$ (post-edit, no test run yet): require mean $s(h) > 0$ with >80% positive sign.
  2. $H_{\text{verified}}$ (post-edit, test just passed, `submit_patch` is correct): require $|s(h)| \ll s(H_{\text{unchecked}})$ (not strongly negative).
  3. $H_{\text{edit\_tokens}}$ (inside `edit_file` `old_string`/`new_string` generation): require near-zero activation so code strings stay unperturbed.
- **Null-space refinement for `A_new` if valid submissions or code edits regress:** Restricting to the selected column indices $S = \text{supp}(\text{mask})$ ($|S| \le 16$), damp response on preservation states $H_{\text{pres}} = [H_{\text{verified}}; H_{\text{edit\_tokens}}]$ via ridge projection on the $S \times S$ sub-Gram matrix:
  $$A_{\text{new}, S} = (u^T W_{\text{eff}, :, S})\left(I_{|S|} + \lambda_{\text{pres}} H_{\text{pres}, S}^T H_{\text{pres}, S}\right)^{-1}$$
  This preserves the exact sparse column support $S$ while suppressing interference on valid submissions and code edits.

### Experiment B — Scale-calibrated gain bracket (`K = 1` vs. `K = 16` columns)
Because `A_new = mask * (u @ W_eff)` is unnormalized, $\|A_{\text{new}}\|_2$ grows roughly as $\sqrt{K}$ when moving from the strongest single column ($K=1$) to $K \le 16$ positive-scoring columns.
- Alongside the baseline `gain = 0.25`, record the relative FFN perturbation ratio $\rho = \|\Delta y(h)\|_2 / \|W_{\text{eff}} h\|_2$ on discovery prefixes.
- If $K=16$ at `gain = 0.25` exceeds $\rho > 0.15$ (the threshold above which `iter_25` triggered `FileEditError` spikes), also test `gain / sqrt(K)` (or a 3-point bracket `gain in {0.10, 0.25, 0.40}`) matched in effective output norm to the $K=1$ candidate.

### Experiment C — GeGLU pre-gate comparison (`gate_proj` + `down_proj` vs. `down_proj` column mask)
If the linear `down_proj` column mask $A_{\text{new}} h$ still fires during `edit_file` argument generation under all-token application:
- Test pairing the selected column mask $S$ ($|S| \le 16$) in `down_proj` with a rank-1 `gate_proj` row edit targeting those same $S$ intermediate FFN columns (`target_modules: ["gate_proj", "down_proj"]`, `r = 2, lora_alpha = 2`).
- Driving the pre-GELU gate of columns $S$ negative ($\le -3.0$) on `verified_submit` and `edit_file` contexts exploits $\text{GELU}(+3) / \text{GELU}(-3) \approx 750\times$ to silence the new `down_proj` slot outside unverified post-edit turns.

### Experiment D — Second verification behavior if needed (`read_file` continuation on long signatures for `fastapi_14258`)
If the post-edit public-API check flips `rich_3052` and/or `rich_3934` (`5/15 -> 6/15`) while `fastapi_14258` still fails before reaching a valid edit because it pastes code inside a truncated 140-line function signature:
- Run the exact same paired-decision column-ranking pipeline on `truncated_signature_read -> read_file(next_lines)` vs. `blind_edit_inside_signature`, and compile it into Slot 2 (`r = 3, lora_alpha = 3`).

---

## Compiler (`recipe.py`) & verification checklist

1. **Add `MODE = "explicit_factors"` to [recipe.py](recipe.py):**
   - Bypass `sparsify_topk()` unit-normalization and `ORTHOGONALIZE_B` Gram-Schmidt rotation when writing explicit `(A_new, B_new)` factors.
   - Support **union of active layers** (`ACTIVE_LAYERS = sorted(set(CHAMP_LAYERS) | set(NEW_LAYERS))`):
     - Slot 0 holds the exact `iter_04` champion factors on `[29, 31, 34, 37, 38]` and exact zeros on any non-champion layer.
     - Slot 1 holds `(A_new, B_new)` on the shortlisted edit layer(s) and exact zeros on all other active layers.
     - Set `"r": 2, "lora_alpha": 2` in `adapter_config.json` so PEFT scaling is `lora_alpha / r = 1.0` everywhere.
2. **Control adapters required before benchmark promotion:**
   - **Zero-padded champion control (`r = 2, lora_alpha = 2`):** Slot 0 = `iter_04`, Slot 1 = `0`. Verify identical output logits and `adapter_model.safetensors` load behavior against `iter_04` (`r = 1`).
   - **Norm-matched random control (`r = 2, lora_alpha = 2`):** Slot 0 = `iter_04`, Slot 1 = random $K$-sparse `A_rand` and random `B_rand` matched to $\|A_{\text{new}}\|_2$ and $\|B_{\text{new}}\|_2$.
3. **Round-trip & all-token KV-cache verification gate (3-minute Colab L4 check before 40-minute `QUICK_15` run):**
   - Reload saved `adapter_model.safetensors`, verify `|(B_1 @ A_1) @ h - B_new (A_new @ h)| / |B_new (A_new @ h)| < 1e-3` in BF16 on cached `h`.
   - Run greedy autoregressive generation (`temperature=0.0`, fresh KV cache, all-token LoRA active) on held-out decision prefixes and verify:
     1. Unchecked post-edit prefixes emit a verification tool call (`run_command` with `pytest`) whose command actually executes and exposes the defect (e.g., `Prompt.ask` in `rich_3052`).
     2. Verified post-test prefixes still emit `submit_patch` (`0%` regression on valid submissions).
     3. Replay of `iter_04` `edit_file` turns on `rich_4077` and `rich_3882` produces valid JSON/Python with `0` syntax leaks.

