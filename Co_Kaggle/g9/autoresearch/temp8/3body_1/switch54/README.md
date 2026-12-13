# Sealed replay

`evidence.tar.gz` (55136 bytes), SHA-256 `5767417fba85ed6dcb77d5082d8d0cae6f3abf1653e2643f909277d6ad484df6`.

```sh
sha256sum evidence.tar.gz
tar -xzf evidence.tar.gz
cd switch54
sha256sum -c checksums.txt && sh run.sh replay out /path/to/local_replay | cmp - audit.json
```

The archive contains the unchanged source README and manifest. Replace `/path/to/local_replay` with the checkout containing the pinned `autoresearch/common/metric_v20.py`.

---

# Two transverse tooth normals at n54: both decisions unresolved

**No 54 was found, and neither finite menu was exhausted.** The 53-unit
control is legal on all three v20 reads of the same saved bytes at
7.82400006824. This is wider than S13's n53 scalar 7.822875655532302.
The target was 54 in at most 7.824001 versus S13 7.846667192843496,
a conditional direct saving of at least .003084478. There is no offer,
transfer, or measured gain. No archived position data entered this test.

## Generated controls

Use W=7.824, h=W−7, and Tm for unit upright cells at inward integral
corner indices i,j≥0, i+j<m. Only T5 NW and T6 SE (36 units) are fixed.
Two SW cap centers (.5,.5),(.5,1.5) and three NE cap centers with inward
coordinates (1.5,1.5),(1.5,.5),(.5,.5) occur in both controls. These caps
and all other control seats are *selectable*, not mandatory, in the menus.

Set (c,s)=(9471,4600)/10529, u=(c,s), n=(s,−c).
With NW tooth A_i=(1+i,W−5+i), SE tooth B_i=(W−6+i,1+i),
the projections (B_i−A_i)·n and (B_{i+1}−A_i)·(c,−s) both equal
c+h(c+s)=2.000712698… . Two units may fit in series along either
normal; that projection alone does not establish a packing.

* **53:** for j=0,…,5 use respective i=0,1,2,2,3,4. For each j put
  two unit centers at (c+2s+.5+j)u + (A_i·n+.5+r)n, r=0,1. Both
  have bearing u. All 1,378 pairs and 212 wall conditions pass.
* **45:** instead use just one shared A₂. Put centers at
  A₂+(.5+r)n−u/2, and A₂+(.5+r)n′+u′/2, r=0,1, with u′=(s,c),
  n′=(c,−s), orientations u and u′ respectively. The two nearest
  centers differ by (c,c), with projection c(c+s) on u, exactly the
  combined support (1+2cs+c²−s²)/2. All 990 pairs and 180 wall
  conditions pass, including the 41 exterior seats. This is a
  local viability test, not a 54 or evidence of method superiority.

Both exact controls permit contact. Only the complete 53 baseline
was required to be serialized. Centers were dilated about the box
center by 1+10⁻⁸; measured width is slightly smaller than the dilated
containing box. Any separating axis initially has combined support
≥1 and any wall half-support is ≥.5. Thus the guaranteed clearances
before transport are ≥10⁻⁸ per pair and ≥5×10⁻⁹ to the **dilated**
walls. For each parsed pose the exact rational center L1 discrepancy
plus absolute sine and cosine discrepancies bounds any vertex motion.
The latter use alternating Taylor tails on [0,1.2] against the exact
bearing. All three routes had error bound <10⁻¹⁵; subtract twice
the bound for pairs and once for walls. Actual v20 acceptance and
sides are recorded separately in out/trial.json.

## Equal opportunities; distinct finite dictionaries

See PLAN.md for the frozen generation order. Keep the primary
bearing and all 17 known nonfixed seats, plus the same upright
alternatives. Add one other direction: a nearby (2379,1100)/2621
control or the cross direction (s,c). Both have 2,193 raw slots.
After exact wall and all fixed-pair filtering plus deduplication
there were 490 common seats and 428 versus 433 private ones.
Retain the first 428 in both under the same phase priority. A
graph edge means two alternative units clear each other under
exact rational separating-axis tests. Both graphs still contain
the original 17-clique. The switchback quartet is in the cross menu.

| Arm | Effective | Pairs checked | Compatible | Nodes | CPU s | Decision |
|---|---:|---:|---:|---:|---:|---|
| Nearby | 918 | 420,903 | 335,410 | 110,896 | 19.901627 | time cap |
| Cross | 918 | 420,903 | 333,541 | 143,519 | 19.902686 | time cap |

The one decision in each arm sought an 18-clique (36+18=54), not a
continuous optimum. The 20 s guards with a .10 s exit margin fired
before 500,000 nodes. Total trial CPU 42.668617 s of 90. The completion
flag records that both bounded attempts finished, **not** optimality.
No exhausted-tree certificate or 54 bytes exist. Node counts depend
on the clock and do not rank quality. No additional attempt was made.

## Static replay only

    sha256sum -c checksums.txt
    sh run.sh replay out | cmp - audit.json

Pass a third argument to run.sh for the directory containing the pinned
autoresearch/common/metric_v20.py package (defaults to ../../local_replay).
Its v20 notebook SHA-256 is
62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703.
The replay regenerates the exact menus, verifies both controls, checks
the saved 53 bytes with pandas and v20, and independently reconstructs
all fixed and pair tests for the two effective graphs via the relative
angle support formula (1+|cos Δ|+|sin Δ|)/2. It does not rerun or
extend either capped search. The .txt rows are x y bearing-index as
rational strings; .adj is the row's hexadecimal compatibility bitset
with the first row at bit zero. trial.py is preserved for provenance.
