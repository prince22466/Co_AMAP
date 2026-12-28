# V78: fix V77's Kaggle runtime error

V78 is a minimal, standalone fix to [Version 77](../../submissions/submission-nb%20-%20Version%2077.ipynb), not a new model or policy. V77 and its research files remain unchanged.

## Reported error
The hosted gateway reported `NameError: name 'V77_AUDIT' is not defined` within `v77_choose()`. The optional diagnostic callback was referenced with a bare global name even though it may be absent from the execution namespace. The optional shadow-mode flag had the same risk. The exact reason the hosted namespace lacked that variable is not established by the log.

## Minimal changes
- Resolve the optional audit callback with `globals().get('V77_AUDIT')` and invoke it only if callable.
- Resolve `V77_SHADOW` with a default of false so normal action selection works without diagnostics.
- Leave the adaptive opening algorithm, thermal model, candidate ordering, scoring, legal action limits, native vetoes and controller state unchanged. Internal V77 function and history names remain deliberately unchanged (they describe the inherited features).

## Validation
- The original V77 produces the same NameError in a public-input callback replay when both optional globals are removed. [Failure receipt](receipt-v77-no-globals-failure.json).
- V78 completes [576 archived public callbacks with both globals absent](receipt-v78-no-globals.json), through its first adaptive command at step 575 (Tuesday 05:55), rather than failing. Exact equality of the SHA-256 digest of normalized continuous/discrete command streams against [V77 with diagnostics available](receipt-v77-normal.json): `07ac9fabdd5d03cfb3c10ec1439602ea06a26bbc999fcdd4207485d9d604a4c2`. V76 reproduces the archived commands in both replays. As before, stop at the first divergence from V76 to avoid evaluating a different action against the wrong subsequent states.
- All **15 deterministic tests** pass (14 inherited tests plus missing-globals regression).
- No new physical simulator steps, training, score improvement, or full hosted Kaggle qualification are claimed. This fixes the reported exception and verifies the intended decision stream on the replay fixture, not every possible runtime problem.

## Rebuild and replay
The standalone submission is [submission-nb - Version 78.ipynb](../../submissions/submission-nb%20-%20Version%2078.ipynb). The builder refuses any base other than the exact merged V77 SHA-256 `3b19200f1fbc7515474361da147133d822ec9b0134f6f0228cfe27a79201a71c`. Corrected V78 SHA-256 `f3dcc04e055b4e9ba49e3c33bddb82f20c9c8d0cfa6cf4acd6643c5a349f79cd`.

From the repository root:

```bash
python Co_Kaggle/g8/other_training/v78/build.py
python Co_Kaggle/g8/other_training/v78/test_runtime.py -v
D=Co_Kaggle/g8/other_training/v78
python "$D/replay_public.py" --repo "$PWD" --io "$V76_PUBLIC_IO" \
  --v76 "Co_Kaggle/g8/submissions/submission-nb - Version 76.ipynb" \
  --v78 "Co_Kaggle/g8/submissions/submission-nb - Version 78.ipynb" \
  --steps 576 --live-first --without-diagnostic-globals
```

The optional last command needs the official simulator dependencies and existing **public** V76 observation archive; it uses only static building metadata and archived observations, and never advances the physical simulator. To reproduce the failure, set the candidate path to the original V77 with the same arguments; to reproduce the normal V77 receipt, omit `--without-diagnostic-globals`. The user must run V78 on Kaggle to establish hosted success.
