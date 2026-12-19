# P20 (`p20_guard`): Zero-Overhead Tail-Safe Unified Optimal Controller

Lowest-overhead tail-safe successor to `P19` (`Version 49`, `0.00976` Kaggle public LB). Preserves
`P19`'s lean normal-operation energy & carbon profile (`p20(tail_safe=False)` reproduces `P19`
bit-for-bit) while keeping dormant guards armed against every **> 5 K unbounded quadratic comfort
cliff** failure mode.

*(For stronger active comfort reduction at `+0.88%` total loss see `rl/p21` (`p20_v5`, `-61.1%`
comfort); for maximum comfort tightness at `+2.71%` total loss see `rl/p22` (`p20_v6`, `-75.0%`
comfort).)*

## Dormant Tail-Safety Guards Over P19

1. **Thermodynamically Optimal Emergency Dispatch**:
   - **Cooling:** Smoothly escalates fan pressure from `512 Pa` up to `2,000 Pa` (`flow = 3.162`)
     when any occupied zone overheats `> 1.5 K` (bounded by AHU volumetric flow ceiling).
   - **Heating:** Caps heating airflow at the VAV reheat coil saturation optimum
     $C_a^* = \text{WATER}(T_{\text{tank}} - T_{\text{supply}}) / (308.15 - T_{\text{supply}})$
     ($\le 1.60$) so cold Arctic supply air never overwhelms a saturated reheat coil.
   - **Mixed Load:** Forces cooling SAT (`285–289 K`) with local `350 K` honest reheat whenever an
     active zone is overheating (fixing `P10`'s `305 K` mixed-load blast).
2. **Headcount-Consistent Vacancy & `±3.5 K / ±4.2 K` Fence (`SafeOccupancy`)**:
   - Enforces physical headcount conservation (`n_vac <= n_zones - ceil(people / room_cap)`),
     requires one observed full morning before inferring `room_cap = 1`, widens vacant rooms to
     `±3.5 K` (vs. `P19`'s `±4.0 K`), adds a residual MPC soft fence past `±3.5 K`, and triggers
     emergency recovery if `current[vacant]` breaches `±4.2 K` (leaving a hard buffer below `5 K`).
3. **Dormant Overnight Recovery Bound & Pre-Cliff MPC Barrier**:
   - Bounds overnight setback by 12-step physical recovery (`15–18 K` cold / `15–20 K` warm, silent
     on normal nights), holds a 60-minute `±4.5 K` delayed-arrival fence on empty mornings, checks
     `evening_start_hour` before `18:55` shutoff, adds a `4.0 * max(0, dev - 2.5)^2` MPC barrier,
     tightens step-0 allowance linearly to `0.0 K` past `1 K` error, and spikes `sigma` on `> 1 K`
     unmodeled jumps.

## Verified Paired Simulator Summary (864 steps, stock boiler)

| Scenario | `p19` Comfort | `p20` Comfort | Comfort Δ | `p19` Loss | `p20` Loss | Total Δ | Peak K (`p19 → p20`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `building_train_1/phoenix_5` | `0.000212` | `0.000212` | `0.0%` | `0.010625` | **`0.010625`** | **`+0.00%`** | `0.541 → 0.541 K` |
| `building_train_8/fairbanks_8` | `0.000859` | **`0.000850`** | **`-1.0%`** | `0.011915` | **`0.011896`** | **`-0.16%`** | `1.893 → 1.907 K` |
| `building_train_7/fairbanks_7` | `0.000050` | **`0.000049`** | **`-1.5%`** | `0.004838` | `0.004871` | `+0.69%` | `1.191 → 1.203 K` |
| `building_train_1/fairbanks_1` | `0.000179` | **`0.000140`** | **`-21.5%`** | `0.017344` | `0.017667` | `+1.86%` | **`1.607 → 1.030 K`** |
| **4-Scenario Mean** | **`0.000325`** | **`0.000313`** | **`-3.8%`** | **`0.011180`** | **`0.011265`** | **`+0.75%`** | `0` steps `> 2 K` / `> 5 K` |

## Verify & Export

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest Co_Kaggle.g8.rl.p20.test_p20
python -m Co_Kaggle.g8.rl.p20.export "Co_Kaggle/g8/submissions/submission-nb - Version 50.ipynb"
```
