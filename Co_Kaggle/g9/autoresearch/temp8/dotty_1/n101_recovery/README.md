# n101 sealed n102-only bearing-role exchange: failed recovery gate

The experiment was reserved as the eight-pair test in the [incumbent Pareto design](../incumbent_pareto/README.md). The fitter's only coordinate input is the 102-row fixture, SHA-256 `eab7e56c12d7644f985aaa004bb893cf02473f08256f1ee0589862be1423a33c`; `seal.py` exports it from pinned S13 without inventing or changing coordinates, and `run.py` refuses any other fixture hash. No n101 reference positions are available to the fitter: it sees only the numerical S13 side **10.535533905932770**. Each of the eight physically exact deletion-only n102 derivatives retains 101 unit squares at **10.605828696431589**, so the predeclared 90% recovery gate is **10.542563384982651**. It is not a score-gain threshold.

At the two outer quartiles of the actual n102 tilted corridor, nominate three tilted→axis and one axis→tilted role change at each end. Both arms switch the same eight bearings. Combine measured contact/wall impulses with actual unit-square two-axis chord overload to choose a joint correspondence from an exhaustive **24×24** partner-matching bank. The scrambled comparator deranges that correspondence independently at each front, keeping roles and the full per-front movement-length multisets identical. Its geometric seed is intentionally not chosen by the structural intervention. The same objective and common budgets then free every pose. All arms use exactly **1,500 native SAT evaluations** across four walls; final fixed-axis or uniform guard repairs must produce a true legal layout and a narrower reported physical result than alternatives to be selected. Initial chord merit uses sampled abscissae, not a continuous uniqueness or optimality certificate. No physical path is claimed through intermediate overlaps.

| n102 removal | Coupled exact n101 | Scrambled exact n101 |
|---:|---:|---:|
| 23 | **10.745421305107** | **10.669814340631** |
| 44 | 10.825355652602 | 11.000040797663 |
| 100 | 11.479355285285 | 11.000025391545 |
| 77 | 11.556453442302 | 11.000012294516 |
| 95 | 10.785124975377 | 11.000366487824 |
| 45 | 10.848003152822 | 10.824041312701 |
| 5 | 10.818846626608 | 11.000021065174 |
| 65 | 10.823835726752 | 11.000120277161 |

**Gate failed.** Coupled starts reduce sampled chord penalty on 8/8 masks and SAT-plus-wall energy on 7/8; the final physical coupling wins four of eight matches by >.001. Six of eight coupled endpoints keep four to six nominated bearing changes and clear the contact-change test. Nevertheless, **0/16** fitted/verified endpoints beat even the untouched deletion-only starting width, let alone the real recovery gate. The best exact result is the scrambled 10.669814340631, not a material or offer. A low raw chord-load snapshot or an optimized soft penalty cannot override the verified width. Stop this intervention as preregistered; no further fits or transfer, no n101 or descendant offer, no release candidate, and no submission.

All 16 exact witnesses pass independent **saved-byte** Decimal, Python repr, pandas round-trip, and pandas default routes. A clean replay reproduced every saved CSV and all three receipt JSONs byte-for-byte, with wall time 4.58 s using at most two workers.

## Replay

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
M=autoresearch.temp8.dotty_1.n101_recovery
D=n101_recovery_replay
mkdir -p "$D"
python -Wignore -m "$M.seal" submission_13.csv "$D/fixture.csv"
python -Wignore -m "$M.run" "$D/fixture.csv" "$D/run"
python -Wignore -m autoresearch.temp8.dotty_1.target318.witness_audit "$D/run"
```

Receipts: main `24e5bb27f484f4dced78bfc971ab141ef9388fbb760e7bf0e9045172fd81500a`; independent audit `da37b1e780d60009a753e68b4f4de602e4c71029e88bb449bff21f75187fe23a`. Both best exact witnesses are on removal 23: coupled `d88423fb3aa516d6be01529146eb6a3fbf35bceabca5ce80afb4e12c8b27feea`; scrambled `234d7a5d1268f71533a1b73f0e947f6f8718199d6f586144854fe047cac11d95`. Generated `shear.so` is never an artifact; it was used only as a true-unit zero-shear SAT kernel.

Parent replay reproduced all documented receipts and saved CSVs byte-for-byte. The archived reports and witnesses are in `../incumbent_pareto/n101-first-receipts.tar.gz` (archive paths relative to `autoresearch/temp8`).
