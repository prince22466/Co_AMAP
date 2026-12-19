# P24: historical building similarity + online adaptation

**Research candidate.** The promotion requirement is at least 20% lower local loss than P20 on the full, paired, building-disjoint panel. A short rollout or a cold-start comfort win does not satisfy it. There is no public Kaggle result for this policy.

## How it works

```text
Historical training observations             Unseen building's gateway metadata
            |                                             |
  Fit one donor record per building            Build geometry/HVAC fingerprint
            |                                             |
            +--------> nearest eligible neighbors <-------+
                                  |
                     shrink estimates toward P23
                                  |
                   initialize each zone's P23 observer
                                  |
 Sensor history ---> update thermal response and forecast weights
                                  |
                 P23 comfort guards and HVAC dispatch
```

- **Offline:** `fit_prior.py` replays explicitly selected training scenarios and records their thermal estimates, not their rewards or best validation scores. The fingerprint uses gateway-visible layout, zone count and HVAC topology. It does not use a building label, weather-station ID, or future observations at run time.
- **At reset:** `prior.py` excludes the target layout and any evaluation-excluded building IDs, then uses distance, sample support and neighbor agreement to shrink the historical gain, thermal lag, heat exchange and model weights toward P23's cold-start estimates. Missing metadata or no acceptable neighbor leaves P23 unchanged.
- **At each step:** `model.py` uses the existing P23 temperature and equipment observer. The historical contribution to forecast-model odds fades on informative comparisons; the physical parameter estimates update from local data. P23's action bounds, comfort safeguards and dispatcher are retained. This is system identification and predictive control, not a learned RL actor.

## How to load it

`from Co_Kaggle.g8.rl.p24.checkpoint import load_policy`

Call `load_policy()` once per episode. It loads the packaged
[`donor_bank.json`](donor_bank.json) without requiring a target building ID.
Use `load_policy(transfer_prior=False)` for the P23-equivalent ablation.
The packaged bank comes from four 432-step cold-weather replays on training
buildings 1, 2, 4 and 7 (occupancy seed 384271; convection seed 384272).
That is one Fairbanks replay per building, not a climate-general fit.

## How to evaluate

Run from the repo root in the existing Smart Buildings simulator environment:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest discover -s Co_Kaggle/g8/rl/p24 -t .
python -m Co_Kaggle.g8.rl.p24.fit_prior --out /tmp/p24-donors.json \
  --case building_train_1/fairbanks_1 --case building_train_2/fairbanks_2 \
  --case building_train_4/fairbanks_4 --case building_train_7/fairbanks_7
python -m Co_Kaggle.g8.rl.p24.benchmark \
  --prior-bank /tmp/p24-donors.json --out /tmp/p24-gate --require-target
```

Compare P20, P23 and P24 under identical parameters and occupancy/convection draws. Report the first three hours from reset and the first three occupied hours separately: reset can occur on a weekend with zero discomfort. The full score uses exactly 8,640 steps and equal building weights, with seed and building breakdowns. Energy and carbon are scored components, not raw kWh or kg. The historical P23 transfer pilot is a diagnostic; its 432 steps on two buildings are not promotion evidence.

The fixed P24 evaluation split excludes buildings 5, 8, 0500 and 0501 from donor fitting. It is not a new secret test: earlier controller versions used some of these scenarios in development. Do not select P24 variants on this panel or replace the P20 comparator with P23. The no-prior ablation isolates the historical initialization from online updates that P23 already performs.

## Why the 20% target also needs equipment savings

The [archived paired P20/P23 trials](../p23/paired.json) are a useful scale check.
On the four 432-step transfer cases, P20 averaged 0.00310587, including 0.00026832
discomfort. Eliminating that component entirely would save only 8.64% of total
loss; to hit 20%, energy plus carbon would still have to fall by at least 12.44%.
On the original four development cases the analogous figures are 2.87% and
17.64%. These figures describe the archived runs, not the new P24 panel and
not a bound on what a better controller can save in energy.

### Rejected heating experiment

Separately, a 432-step stock-simulator test on building 8/Fairbanks 8, paired at
seed 184271, lowered the hot-water target under guarded low-load conditions.
Against P23 it cut gas consumption from 1,016.45 to 916.27 kWh and loss from
0.01043817 to 0.01021802, but discomfort rose from 0.00008808 to 0.00083953.
In the paired measured-tank-meter sensitivity run, actions and discomfort
were unchanged from their stock counterparts, but the variant's loss rose
7.74% vs P23 and gas rose 0.50%. The apparent stock gas saving was therefore
not robust to the accounting assumption. The diagnostic change is **not
included**. See [the four receipts](results/rejected_water_reset.json).
A follow-up should test a heat/coast schedule with both meters while preserving
comfort rather than relying on a lower commanded temperature alone.
