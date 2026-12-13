# n53 | a shared ninth tile between staggered four-runs

**Negative.** Both reconstructed straight controls fill 52 at the material
gate. The paired join really places a ninth oblique unit between two
reoriented four-runs but the independently regenerated banks return fewer
seats. Net 50 at the gate. A contact crossover at 7.819087212072094,
above material but below the incumbent, recovers one, still only 51.
Conservative all-bearing covers saturate the straight and joined charts at
52 and 51 respectively. No full-size receiving seat for a 53, no fitter.

From the G9 directory: `python -B -m autoresearch.temp8.dotty_1.astra63_rail53.run`. Single process.
Generates six hard controls and receipt.json. Only owned n52 coordinates
were read; the n53 width 7.822875655532302 is a scalar reference.

## Shared bridge and repaid roles

Use C=7.817870 nominal (gate 7.817875655532302). Define
(U,V)=((x+y−C)/√2,(x−y)/√2). The source is a continuous line of eight
diamonds with 44 uprights. Reconstruct the two bank starts from scratch
at the SE and NW corners, ten each in ranks 1+2+3+4. The other **24**
source axial units including both diagonal corner caps are not retained;
they and any further seats must be physically paid. The original intact
rail and a split at its original positions are matched null controls.

In the staggered construction let s=sin(t), c=cos(t), e=(c,−s), f=(s,c)
in the UV chart. Two runs have centers ±[f+(.4+j)e], j=0..3, and a ninth
tile at the origin. All have world bearing 45°+t. The two nearest tiles
touch opposite edges of that bridge over .6 of a unit each. This buys a
real seat, **not** a count inferred from an apparent cavity.

A SE post at (C−.5,5.5) and a deeper post at (C−4.5,2.5), indices
15,25 in the new post catalogue, must clear opposite rail faces. Their
centers in UV are (5,C−6)/√2 and (−2,C−7)/√2. Support half-sum
.5+c/√2 gives the requirements on those chosen faces

    5s + (C−7)c ≥ 3/√2
   −2s + (C−8)c ≥ −1/√2.

The half-turn mates pay the same tests. Translating the pair of rails
relative to the box redistributes the two signed margins but cannot
improve their minimum across opposite banks. The two implied widths
decrease and increase respectively on 0–18°. At equality,
7s+c=2√2 gives s=(14√2−√42)/50, t*=15.44807612404585°,
C*=7+(3/√2−5s)/c=7.819087212072094. All four contacts physically occur
in the crossover array. This is a threshold for these support choices,
not for every possible arrangement.

At material choose t=15.5°, translating the entire 4+4+1 by −δ f where
δ=.002076051724599 bisects the unequal signed shoulder gaps. Three
of the four post clearances are positive (.004195, .0000424, .0000424),
one is negative (−.004110). Count the resulting mixed return, not the
four projected claims.

Matched construction policy: in each case enumerate both banks together,
including corner-registered posts, both end caps, the actual bridge if
legal, and contacts obtained by intersecting every nonparallel pair of
support or wall lines for the same eleven angle representations
(receipt.json; two are equivalent modulo 90°). Keep only real SAT
contacts and solve the finite compatibility problem after open-neighborhood
dominance, 30,000-node cap each. None reached the cap. The optional key
control **retains the same eight changed poses**, not an artificially
forbidden ninth: the menu chooses the same key itself, and changes some
other bearings. No count is attributed to requiring the key.

| Construction | Tilted + upright | Hard total | Padded side |
|---|---:|---:|---:|
| Original n52 | 8+44 | 52 | 7.707108122607909 |
| Intact and regenerated banks | 8+44 | 52 | 7.817871363574 |
| Same original split poses | 8+44 | 52 | 7.817871363574 |
| Changed poses, optional key | 13+37 | 50 | 7.817871363574 |
| Changed poses, forced key | 10+40 | 50 | 7.817871363574 |
| Analytic crossover only | 9+42 | 51 | 7.819088575890 |

Each output has all walls and 1225–1326 pair checks nominally and after
a 1.0000002 dilation of centers plus (1e−6,1e−6), **not** dilation of
unit sides. Positive SAT margins >1.99e−7. Six Decimal, Python, pandas
default and pandas round-trip tests each passed the pinned v20 reader.

## Scope of the obstruction

For each cover the containing square may extend to 7.82288. Retain the
20 corner starts and either the original 8 or the 9 shared obliques
(reference t*, centered at nominal C, λ=.40). Allow every one of these
anchors to shift independently by ±.0045 x and y and spin by ±.4°.
The code verifies membership of all regenerated hard arrays in their
respective guards and maps their free units back into distinct classes.
In particular the linked, optional and crossover all lie in the same
29-anchor guard. This doesn't cover arbitrary translations, bearings or
redesigns of the initial bank ranks.

Each anchor still contains an aligned smaller proxy of halfside .49:
.49(1+.4π/180)+.0045√2 < .5. Completely unrestricted additional units
are covered by center cells of side 1/k and na angular intervals modulo
90°. Their inscribed proxy side is 1/(cos ε+sin ε)−1e−8 with ε=π/(4 na).
Screen against the walls and all anchors using favorable projected cell
uncertainty. To coexist, two surviving cells need center distance at least
one and some separating axis of one proxy, allowing minimum projection
of all opposite orientations and favorable shifts on each tested axis.
Keep ties with outward guards. Fold open neighborhoods by inclusion,
then directly recheck that every resulting color class has zero internal
possible-coexistence edges. A cell cannot contain two centers. These are
conservative numerical covers, not claims of formal exact arithmetic.

* Straight k=16, na=48, 94,333 center-bearing possibilities. All 2,982
  cells color into 24 classes; 28+24=52 is physically attained.
* Shared k=32, na=64, 366,789 center-bearing possibilities. Split the
  surviving cells by a deterministic partition (no exclusion between
  different pieces required). Upper counts are 1+1 for the corner caps,
  3+3 for the short lobes, 7+7 for the long lobes. Thus at most 29+22=51,
  tight at the crossover, **not** a claim of 51 at material.

The crossover therefore cannot recover the two missing units even if the
entire remaining banks switch to unrestricted angles and positions in
this chart. The gate failure survives a real change of payment mechanism.

