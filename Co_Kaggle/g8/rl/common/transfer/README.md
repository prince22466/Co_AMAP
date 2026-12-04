# Transfer benchmark for submissions V33 onward

The panel pairs ten existing Building 5 and 8 evaluation cases with twelve fresh building/weather combinations. It excludes the four buildings used for P6/P7 fitting. The two new floor configurations come from the organizer's generator, using seeds 500 and 501 in one batch so envelope materials are stratified. Geometry sampling uses the observed min/max of the six shipped buildings for width (318–430), height (188–301), minimum room size (25–35) and requested AHU count (3–9). Building 0500 uses four floors and layout seed 502, which passes the generator’s minimum zone-area check. Building 0501 uses two floors and layout seed 501. Each building receives one unused recorded window from each of Atlanta, Denver, Fairbanks, Phoenix, and Singapore, plus a Minneapolis window. The standard training manifest includes no Minneapolis scenarios. Both the configs and the exact pairings are frozen here. Replaying a different policy never changes a case.

From the repository root, using Python 3.12:

```bash
python -m pip install -r Co_Kaggle/g8/rl/p0/requirements-simulator.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m Co_Kaggle.g8.rl.common.transfer.benchmark prepare --work /tmp/g8-transfer
python -m Co_Kaggle.g8.rl.common.transfer.benchmark score --work /tmp/g8-transfer --workers 4 --versions 33 34 35 36 37 --report transfer.json
python -m unittest Co_Kaggle.g8.rl.common.transfer.test_benchmark
```

Preparation writes generated layouts, zone maps and Gin files to the work directory. Gin embeds the generated paths, so rerun preparation if the directory moves. PyTorch is needed for V33's embedded network. The score command executes the policy class passed to the notebook's inference server and accumulates the simulator's actual rewards through termination. Each scenario contributes one absolute mean reward. Version comparisons use the same seed for a given case.

The report gives separate existing, new and combined means. The combined panel weights all 22 scenarios equally. It includes a second estimate anchored at the V33 public score: public(V33) + raw(candidate) − raw(V33). Its V33 match is by construction. The signed error on later scored versions measures how well the local change transferred. Public targets come from the submission ledger. Pending versions still get a raw score and a prediction. Use the raw scores for model selection and inspect the errors against subsequent public results.

## Historical comparison

The opt-in GitHub Actions backtest runs V33–V37 on one case per job and collects 22 validated case files in the historical-transfer-scores artifact. Trigger it manually or include `[run-transfer-backtest]` in a benchmark PR description before marking the draft ready for review. Failed jobs can be retried individually.

For the calibrated estimate, use `python -m Co_Kaggle.g8.rl.common.transfer.calibrate transfer.json calibration.json` with V33 through V37 included in the score command. This keeps the V33 intercept and fits the V34–V36 changes. Each case can receive between one quarter and twice its equal weight. A quadratic penalty pulls weights toward the equal mix, with a scale of 0.001 public loss. Compare V37 against its public score as the first version excluded from weight fitting. Its public result was already known when this procedure was specified.

## Measured scores

All 110 notebook/scenario pairs reached simulator termination in the [historical run](https://github.com/prince22466/Co_AMAP/actions/runs/47289285916). Lower loss is better. Positive percentages indicate improvement.

| Submission | Kaggle public | Existing, V33 anchored | Combined, raw | Combined, V33 anchored | Calibrated |
|---|---:|---:|---:|---:|---:|
| V33 | 0.03719 | 0.03719 | 0.02607 | 0.03719 | 0.03719 |
| V34 | 0.03735 | 0.03635 | 0.02519 | 0.03630 | 0.03617 |
| V35 | 0.02945 | 0.03361 | 0.02122 | 0.03233 | 0.03052 |
| V36 | 0.02934 | 0.02906 | 0.01836 | 0.02948 | 0.02887 |
| V37 | 0.02268 | 0.02231 | 0.01231 | 0.02342 | 0.02347 |

| Change | Kaggle | Combined, raw | Calibrated |
|---|---:|---:|---:|
| V33 → V34 | -0.43% | +3.40% | +2.73% |
| V34 → V35 | +21.15% | +15.77% | +15.64% |
| V35 → V36 | +0.37% | +13.44% | +5.40% |
| V36 → V37 | +22.70% | +32.98% | +18.71% |

Across V34–V37, the V33-anchored mean absolute error fell from 0.00145 on the original ten cases to 0.00120 on all 22. Calibration reduced it to 0.00088, including three versions used to fit weights. On V37 alone the original panel was closer. The expanded panel still missed V34's slight regression and overstated the gain on V36. Use the paired transitions as well as the score levels when judging a candidate.
