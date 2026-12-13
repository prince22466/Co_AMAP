# n56/n58: detune a bidirectional contact hub; do not reuse this full atlas

An independently generated real **13-square hard precursor** has two
separated four-way junctions and an alternating six-link connector.
Its counted-capacity test rejects the topology for n56/n58, even with
all 26 tilt-center coordinates free under the contact atlas. No S13
poses, outside coordinates, global packing fit, or score candidate.

## Local hard geometry and the tilt budget

Use seven parallel strikes on either axis with pitch h=.999997 in
the nominal box. Keep each gap including both walls <1. A fixed
same-signed bearing θ in [30°,45°] gives c=cos θ, s=sin θ,
q=c+s. A tile is a **proper double bridge** if it crosses both
opposite strikes of its gap cell with positive interior chord;
require that in both directions. Its center phase (x,y) relative
to the cell midpoint satisfies |x|,|y|<δ=(q−h)/2. Here h≥c so
the two chords are on the two sloped tails and their sum is
exactly (q−h)/(cs). An upright tile must cross at least one of
the seven strikes in each direction and contributes unit length.

For n58 at 7.980 and exactly 13 such same-bearing tilts, 45 upright
units plus the tilted chords have to fit in 7×7.980. The tilt
credit must be at least 2.14. At 35.30° total credit is
**2.13941105025**, too small. Credit is increasing on this range:
in terms of q the chord sum is 2(q−h)/(q²−1) and has derivative
−2((q−h)²+1−h²)/(q²−1)². Hence the common bearing exceeds 35.30°
for this inventory. This is not an angle bound on a differently
oriented mixture, or on n56's inventory.

Call a cell a **four-way hub** if it and its four cardinal neighbor
cells all contain a proper same-bearing double bridge. Put the
hub phase in its own rotated coordinates U=cx+sy, V=−sx+cy.
For each cardinal neighbor, only two signed SAT normals may separate:
the other two cannot project to one under these cell bounds. Write
A=c h+qδ and B=s h+qδ. The upper possible separation in neighboring
east/west/north/south cells respectively is

    max(A−U, B+V), max(A+U, B−V),
    max(A−V, B−U), max(A+V, B+U).

For θ<45°, write P=A−1. Since (B−1)<−P, if U>P then the east
neighbor requires V≥1−B>P, but the north neighbor then requires
U≤B−1, a contradiction. The other quadrants follow by quarter
turns. Thus |U|,|V|≤P, and every arm must use its *dominant*
signed normal; B+P=sin(2θ)<1. Here P=(c−s)(h−(c−s))/2.

At **exactly 45°**, A=B=1. Proper (strict) double bridging makes
the alternatives strict, so at least one of the four neighbor
conditions fails in every quadrant of (U,V). A boundary-touching
limit is not a robust hub. The exact centered 45° case is even
worse throughout the rounded path: with rounded square
(1−2r)Q⊕rB₂, its phase half-width is
δ_r=((1−2r)√2+2r−h)/2. In rotated coordinates the exclusion core
of a pair has halfside 1−2r, dilated by a radius-2r disk. In the
right neighbor phase box, at two extreme corners the largest
coordinate is 1−(2−√2)r and the other has magnitude h/√2;
at the remaining corners both magnitudes are ≤h/√2.
Since h/√2−1+2r<√2 r for 0<r≤.5, all four corners lie
strictly inside the full rounded exclusion shape. Convexity
eliminates the whole neighbor phase box, including possible arc
normals. This centered, same-bearing statement is not a verdict
on arbitrary soft trajectories.

Consequences for a detuned hard schedule:

* If θ≥35.30°, two hubs cannot occupy adjacent cardinal cells:
  their x-wise separation on either allowed normal is at most
  c h+2P, **.997637051 or less**. That expression decreases on
  this range because its derivative is
  −s h+(c+s)(2(c−s)−h)<0. They also cannot share an arm in a
  collinear pair of hubs two cells apart: the two dominant signed
  normal gaps need sum ≥2 while their total is ≤2c h+2P<2.
* From 39°, diagonal neighboring hubs cannot share their common
  required arm either. For the east arm of the southwestern hub,
  the two dominant support constraints require U_arm≥1−c h−P
  and V_arm≤−(1−c h−P). Its Cartesian x-phase is therefore at
  least q(1−c h−P), more than δ by **.021617108** at 39° and
  increasing thereafter. Three separated four-way hubs need at
  least 15 distinct tilted units above this angle.
* The isolated 40° five-unit control does have proper double
  bridging and a positive hard hub: its chosen phase has a
  .0244175264 strict margin to the edges of its allowed cell
  phases and at least .0196319145 separation margin along
  dominant hub-arm normals. Its four-parser exact width is
  3.768826053. This is a shape/phase calibration, not an n5 offer.

## Real tilted precursor and the mobile n56 exclusion

The 36° atlas uses two hubs at cells (1,1) and (4,4).
The actual path alternates east/north:
(1,1)→(2,1)→(2,2)→(3,2)→(3,3)→(4,3)→(4,4).
Its middle horizontal step uses -v, not the outward hub's
dominant u. All 13 true unit squares are strict double bridges
with over .00899 phase inset. All 12 declared hard contacts
are real near contacts (true signed SAT max gap below 3e−6).
The finite local construction only solved phase inequalities
of these 13 tilted cells, not 56/58 poses. At 36° this inventory
has total strike credit about 2.15213 at 7.98, so the scalar
bearing budget alone does not reject the layout.

Actual aperture counts:

| container | fixed donor, arbitrary upright cap | true constructed row refill | mobile atlas, arbitrary upright cap |
|---:|---:|---:|---:|
| 7.99995 | 32 upright; 45 whole total | 40 total at 7.990706707 | 42 upright; 55 whole total |
| 7.980 | 32 upright; 45 whole total | 39 total at 7.911934096 | 42 upright; 55 whole total |

The mobile upper **also holds throughout strict <8**: choose
h in [.999997,1) so both wall gaps remain strictly below 1;
we verified one externally enlarged strike-coordinate window for
the entire h interval and every L≤8. This upper keeps only the
13 cells, their same fixed 36° bearings, proper double bridging,
and the twelve declared signed hard contacts in the gap band
[0,3e−6]. All 26 phases move, and all other units are arbitrary
continuous upright units. It is not a claim for additional
nonupright units, different signed contacts or bearing mixtures
or city-block routes after hardening. Inside this class the
atlas falls one short of the independent n56 gate.

For the mobile proof, propagate phase intervals in rotated
axes using the twelve signed contact bands, the hub bounds,
and each square phase box. The guaranteed occupied inscribed
rectangle in each evolving rigid tile is bounded by these
phase intervals. For any vertical or horizontal strike, compute
guaranteed occupied subintervals using directed interval
arithmetic. Each upright tile must contain at least one x/y
strike intersection; a selected marker uses one seat in each of
its complementary strike gaps. Each gap contributes at most
floor(length). A checked bipartite min-cut yields the upper.
Markers and wall windows were expanded and guaranteed chord
segments contracted for the mobile case, so this is not a grid
anchor for remaining upright square centers. Fixed core gives
per-axis caps 33 and 33 reduced to 32 by the joint cut. Mobile
extended window gives 46 and 44 reduced to 42.

**Decision:** retain the detuned alternating path as a search
primitive only if its surroundings or contact family are free
to change. Holding its signed atlas and adding ordinary units,
or equating a soft connected pattern with hard count capacity,
cannot reach this n56 gate. Use a changed bearing/contact
inventory, not repeated fitting of this 13-core image.

## Reproduce

From `Co_Kaggle/g9`:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m autoresearch.temp8.dotty_1.ultra_58_phasehub.assemble autoresearch/temp8/dotty_1/ultra_58_phasehub
python -m autoresearch.temp8.dotty_1.ultra_58_phasehub.audit autoresearch/temp8/dotty_1/ultra_58_phasehub
```

All five physical controls pass the pinned v20 via all four
parser routes. The independent audit reconstructs the analytic
inequalities, guaranteed gaps and integer cuts using directed
46-digit intervals and rechecks the hard links of the archive.
No complete n56/n58 packing, S13 gain, or upload.

## Archived evidence

From `Co_Kaggle/g9`, extract `tar -xJf autoresearch/temp8/dotty_1/check_0943/n56-phasehub-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `463b1e780922047b93fee9ba297ba99d20087a8202e548de1785bdaa0adf9c48`. The n56 native chunks and large primary receipt can be regenerated with the commands above rather than pulled from the archive. Hard endpoint CSVs and the compact comparison are included.
