# V75 resource-scale fallback

Scope: engineering extension of the **exact V74 cleaned notebook** (SHA-256 `89c2997b3088911a1808d21035c318ffdc364c519e25dbd76b76a4058df40536`). No retraining, physical simulation, or hosted verification.

## Controller contract

`V75_STREAM_ENABLED=True` enables stable native fallback. The original dense V72 model's resource guard is checked against its current causal state and a fully warm same-headcount state. This prevents a large steady building repeatedly appearing supported at cold start and then discarding its newly warmed state when the original guard rejects. For an unsupported frame:

- normal learned `supported=False`, room support/admission all false;
- planner-facing `count_prediction` explicitly unsupported;
- `resource_diagnostic` includes the old current and steady estimates and rejection reason;
- the V75 native/hybrid controller path must receive actual native decisions and does not infer a learned veto from an unsupported mask.

The dense supported path delegates unchanged. Once the full steady envelope is safe again the dense observer cold-starts, avoiding stale scaled state transfer. `V75_STREAM_ENABLED=False` is a complete predecessor-path diagnostic ablation.

`V75_STREAM_DIAGNOSTIC_ENABLED=False` **by default**. Optional diagnostic mode computes roomwise transitions/future summaries using the same original frozen weights, full 0..N support, original sign and magnitude likelihood, signed-event and present-count conditioning. The temporary per-room joint is recomputed for the second pass rather than allocating all full-building dense intermediate tensors. `np.bincount` aggregates signed diagonals (reduction order can differ at roundoff). No new learned weights, hidden labels, hard-coded per-room count cap, or claim of calibrated large-building accuracy. Independent diagnostic observer state never flows into the authoritative dense path. Its results are available under `v75_scaled_prediction` / `get_scaling_prediction()`; both explicitly mark no admission authority. V73/V74 planner never reads these diagnostics. The fallback stays disabled by default because it cannot authorize service and would add time.

## Engineering envelopes and timings

The 256 MiB estimated peak and 2,000,000,000 estimated-work ceilings are unchanged. The optional diagnostic uses one-room scratch plus full-width global posterior and DP state, with a conservative doubled original transition work estimate. These are engineering estimates, not measured RSS, latency limits, or a hardware guarantee.

For a stable 16-room/101-person synthetic input:

| | Peak estimate (bytes) | Work estimate | Guard |
| --- | ---: | ---: | --- |
| Original V74 | 269,758,464 | 388,452,132 | Reject memory |
| Optional V75 | 50,364,832 | 770,154,312 | Diagnostic only |
| Optional V75 at 1,000 people | 1,840,626,240 | 430,739,194,118 | Reject both |

Twelve bounded deterministic synthetic backend calls with 16 rooms and headcounts `101,102,100,103,103,101,101,101,101,104,104,101`, with OpenBLAS/OMP threads fixed to 1, measured mean 50.5 ms, later-nine mean 61.6 ms, maximum 103 ms. The 100-person step was dense-supported; all other steps were diagnostic-only. This is one CPU microbenchmark (not a physical simulator or notebook/kernel timing); ~60 ms extra per decision could add around 4.3 CPU hours across 30 fully affected 30-day scenarios, so optional scaled inference is opt-in. Default stable unsupported routing remains bounded and cheap, without giving a diagnostic control authority.

## Tests

`V75_V74_NOTEBOOK=/path/to/submission-nb\ -\ Version\ 74.ipynb python test_scaling.py`

Four deterministic offline tests passed: roomwise/dense transition and future parity at `rtol=1e-10, atol=1e-12`; exact moderate dense backend output parity; oversized 16/101 aggregate consistency including actual lag revision and duplicate reset, 1,000-person reject and dense re-entry; default-disabled diagnostic proof, zero/negative/fractional/NaN/inf headcount parity and malformed-shape predecessor exception parity. The fixture evaluates notebook definitions with a policy-base stub; no physical simulation or training is launched. The runtime-scale fallback is an engineering mechanism, not proof of improved competition score.
