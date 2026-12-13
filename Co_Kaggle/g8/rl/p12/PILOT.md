# P12 paired plant pilot (December 13, 2026)

This is a three-day diagnostic, **not** Group 8's full local panel and
**not** a Kaggle result. Each number is the equal-case mean over the same
four configurations. All 36 trajectories started independently. Shipped
configurations: Building 7 Fairbanks and Singapore, Building 5 Fairbanks,
and Building 8 Denver. All runs used the shipped occupancy and convection
RNG configuration; offsetting the host seeds did not resample those streams.

| Boiler/meter assumption | P10 | P11 | P12 | P12 vs P10 |
| --- | ---: | ---: | ---: | ---: |
| Stock | 0.00389364 | **0.00328098** | 0.00388153 | −0.31% |
| Gas meter uses measured supply | 0.00389290 | 0.00398451 | **0.00388080** | −0.31% |
| Instantaneous boiler response | 0.00351093 | 0.00507880 | **0.00349883** | −0.34% |

P12 was lower than P10 in three cases and tied Singapore in all three modes.
P11 led P12 under the stock meter, but lost its advantage once the gas
meter used actual supply. With instantaneous response it scored **44.66%
worse than P10** and its mean weighted discomfort increased from
0.00001475 (P10) to 0.00115622. P12 retained essentially the same
comfort across both stress modes. Its mean weighted discomfort was
0.00001521, slightly above P10, despite a small total-loss gain. The modeled
comfort guard does not guarantee every closed-loop comfort result improves.

The [machine-readable pilot](results/plant_pilot.json) contains individual
cases, component losses, and hashes. The Version 42 notebook also exactly
matched the local P12 controller on all 864 decisions of a stock replay on
Building 7 Fairbanks, host seed 1064, including 75 AHU interventions. That
check does not establish parity for the remote evaluator.

**Recommendation:** keep V40 as the accepted baseline. Before promoting
P12, rerun the full 42-case stock comparison, then confirm on preselected
occupancy/convection seeds and other buildings. Compare case-level
comfort and record all regressing cases. Do not select on the default
boiler meter alone.

## Seed and gateway smoke check

On a separate 320-step Fairbanks prefix with the measured-supply meter,
we explicitly set the occupancy and convection RNG seeds to 184271 and
184272. Each of V40, V41, and V42 exactly matched its corresponding local
policy at every decision. P10 and P12 both scored 0.00490739 to the shown
precision; P11 scored 0.00486381 on this short prefix. Thus the main pilot's
ranking under a measured meter is not a universal result. See the [seed
and notebook-parity receipt](results/gateway_seed_smoke.json).

```sh
python -m Co_Kaggle.g8.rl.p12.evaluate --case building_train_7/fairbanks_7 \
  --plant measured-meter --simulator-seed 184271 --gateway --steps 320 \
  --workers 3 --out p12_seed_parity
```

## Supplemental warm-weather check

Two more 864-step stock-meter cases (Building 1 Atlanta and Building 4
Phoenix, with their original simulator RNG configuration) confirmed that
P12 need not rely on cold-weather wins. P12's mean fell from 0.00195139
to 0.00192101 (1.56% below P10; mostly Atlanta). P11 scored 0.00235304.
The [warm-weather receipt](results/warm_pilot.json) records all six runs.
These are still shipped cases, not unseen buildings.
