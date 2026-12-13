# n101 final warm-incumbent test: nonrigid perimeter dephasing

**No score gain.** This run deliberately starts from the byte-pinned owned S13 **n101** incumbent, exact side **10.535533905932770**. It is not sealed n102 recovery and never uses n102, imported coordinates, new entrants, or changed tile shape. The best exact result among the new fits is a zero-mode control at **10.535535214223305**, above S13. The material checkpoint **10.530533906** also fails.

## Intervention and control

Recognize the analytic 5×5 core from its coordinates in the actual 45° lattice frame. Apply a nonlinear saddle, staggered stair, or counterbend to core positions and bearings, tapered through its interior. Carry the selected corner/edge displacements and **change in exact projected support** into the 16 specific upright contact neighbors, then attenuate that response through their 36 distinct outward contacts. Multiple separated boundary bearings change together. This does not assign orientation families to vacant slots, enforce old signed separating faces, or search for precision alone.

Three explicit finite amplitudes per mode, each compared with a randomized within-role permutation (identical displacement and rotation vector multisets; labels shuffled only within perimeter, core interior, first contact ring, second contact ring) and a zero-mode arm. Each arm uses the same standard true-square SAT loss, five wall widths, and at most 1,580 native loss calls; all positions and angles are free once the pulse is applied. Every candidate starts and ends with full unit squares. Temporary motions are soft and not claimed to be legal paths. All raw seeds pass the fixed initial maximum pair-penetration gate .245. Directional gradient check error **5.58e-9**, zero-amplitude identity, exact discovered lattice, and analytic 45° single-square chord formula checks pass.

| Arm | Best saved-byte audited side | Above S13 |
|---|---:|---:|
| Coherent perimeter modes | 10.535535339573288 | .000001433641 |
| Scrambled matched vectors | 10.535535645212542 | .000001739280 |
| Zero mode | 10.535535214223305 | .000001308291 |

The coherent seeds changed **4–16** perimeter bearings by over 2° and **4–16** direct outward bearings by over .5°, with lower initial true SAT pair peak than the scramble in 9/9 cases. But the new physical angles did not survive. Across all **27** saved outputs, the largest core-bearing drift is **.462013°** and the largest direct outward-bearing drift is **.002234°**. Some centers traveled and some contacts reopened; not every final contact graph was identical. The tightest coherent result has zero added old-core near-contact incidences (15 lost), two added core/outward incidences, and true polygon slice maxima **10.5355337881 / 10.5355337147**, almost the incumbent maxima on both axes. It did not find a distinct compact branch. This is a measured failure of the three bounded modes, not a proof of global impossibility.

All 27 saved witnesses independently pass Decimal, Python repr, pandas round-trip, and pandas default routes. A clean replay reproduced the candidate CSVs, preregistration, main receipt and saved-byte audit byte-for-byte; main fit replay took 3.50 s with at most two workers. Stop this warm route as well; no n101 or descendant offer, no upload.

## Replay

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
M=autoresearch.temp8.dotty_1.n101_dephase
D=n101_dephase_replay
python -Wignore -m "$M.modes" submission_13.csv "$D"
python -Wignore -m autoresearch.temp8.dotty_1.target318.witness_audit "$D"
python -Wignore -m "$M.audit" submission_13.csv "$D"
```

Receipts: main `b43b734ac4a90352ddf577c8dd3cbb548e58180bdf8fece5899224d0c211138d`; saved-byte four-route audit `1b44234aed7e7a0ece81b3ebd092644556d4d5551a8ca37e957d1d4a885e4970`; orientation/contact collapse `82ddd15df42ff1d5eb98045508e42493fbd1eb076fc026bdee35ae557d05d770`. Representative tightest files are `run/stair4_coherent_101.csv`, `run/stair4_scrambled_101.csv` and `run/counterbend6_zero_101.csv`. The generated native `shear.so` is never an artifact; it was used only as a true-unit zero-shear SAT kernel.

Parent replay reproduced all documented receipts and saved CSVs byte-for-byte. The archived reports and witnesses are in `../incumbent_pareto/n101-final-receipts.tar.gz` (archive paths relative to `autoresearch/temp8`).
