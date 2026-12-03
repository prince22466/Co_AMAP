# Transfer benchmark for submissions V33 onward

The panel pairs ten existing Building 5 and 8 evaluation cases with twelve fresh building/weather combinations. It excludes the four buildings used for P6/P7 fitting. The two new floor configurations come from the organizer's generator, using seeds 500 and 501 in one batch so envelope materials are stratified. Geometry sampling uses the observed min/max of the six shipped buildings for width (318–430), height (188–301), minimum room size (25–35) and requested AHU count (3–9). Building 0500 uses four floors and layout seed 502, which passes the generator’s minimum zone-area check. Building 0501 uses two floors and layout seed 501. Each building receives one unused recorded window from each of Atlanta, Denver, Fairbanks, Phoenix, and Singapore, plus a Minneapolis window. The standard training manifest includes no Minneapolis scenarios. Both the configs and the exact pairings are frozen here. Replaying a different policy never changes a case.

From the repository root, using Python 3.12:

```bash
python -m pip install -r Co_Kaggle/g8/rl/p0/requirements-simulator.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m Co_Kaggle.g8.rl.common.transfer.benchmark prepare --work /tmp/g8-transfer
python -m Co_Kaggle.g8.rl.common.transfer.benchmark score --work /tmp/g8-transfer --workers 4 --versions 33 34 35 36 --report transfer.json
python -m unittest Co_Kaggle.g8.rl.common.transfer.test_benchmark
```

Preparation writes generated layouts, zone maps and Gin files to the work directory. Gin embeds the generated paths, so rerun preparation if the directory moves. PyTorch is needed for V33's embedded network. The score command executes the policy class passed to the notebook's inference server and accumulates the simulator's actual rewards through termination. Each scenario contributes one absolute mean reward. Version comparisons use the same seed for a given case.

The report gives separate existing, new and combined means. The combined panel weights all 22 scenarios equally. It includes a second estimate anchored at the V33 public score: public(V33) + raw(candidate) − raw(V33). Its V33 match is by construction. The signed error on later scored versions measures how well the local change transferred. Public targets come from the submission ledger. Pending versions still get a raw score and a prediction. Use the raw scores for model selection and inspect the errors against subsequent public results.
