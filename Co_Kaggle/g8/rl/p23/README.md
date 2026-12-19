# P23: Building-Agnostic Online-Adaptive Optimal Controller

Extends `P21` (`BalancedTailSafeActor`) to close the two biggest hidden-building adaptation gaps
with **zero offline overfitting** (all parameters adapt online from observations and metadata):

1. **Material Properties (`AdaptiveMaterialZoneResponse`)**:
   - Online 2-node air + latent **thermal-slab** state (`slab_temp`, online-adapted `slab_coupling`)
     to adapt across buildings with `3.1×+` variation in `interior_mass_cv_density`.
   - Online per-zone **outdoor envelope UA** (`ua_env`, K/step per K of `T_out - T_air`) adapted
     via bounded normalized LMS on calm steps to handle `3×+` variation in `exterior_cv_conductivity`.
2. **HVAC Systems (`HvacSystemId`)**:
   - Online boiler/tank **heating & cooling slew-rate** identification (`K/step`) from observed tank
     transitions instead of fixed `0.5 / 0.1`.
   - Per-AHU **volumetric airflow ceiling** auto-identification when `supply_air_flowrate_sensor` is
     exposed (falling back cleanly to `18.5 m³/s`).
   - Metadata-aware **running floors** (`min_damper`, `min_pressure_pa`, `max_recirc`) and **ASHP /
     heat-pump COP(T_out)** weighting in the MPC economic objective.

Setting `adaptive_materials=False, adaptive_hvac=False` reproduces `P21` bit-for-bit.

## Verify & Export

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest Co_Kaggle.g8.rl.p23.test_p23
python -m Co_Kaggle.g8.rl.p23.export "Co_Kaggle/g8/submissions/submission-nb - Version 53.ipynb"
```
