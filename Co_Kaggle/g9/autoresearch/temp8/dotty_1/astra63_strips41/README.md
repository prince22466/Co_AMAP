# n41: an opposed 8+8 shear retains 40 but cannot open a unit seat

**No score offer.** The split keeps all 24 exterior units and all 16 interior units. Its top and bottom centerline openings both accept an upright diagnostic square of side .679049. A matched rigid shift does as well on one side at a time. The independent integer cover below excludes any added square of side .96 or more anywhere for two independently placed, nearly solid 4×2 strips and the specified exterior stops. It is not a bound for unrestricted n41 packings.

## Construction and matched controls

The only source rows read are n40 from the pinned S13 CSV. The input's 24 upright and 16 diagonal bearings and the analytic reconstruction of every center are checked. The original 40-square width is 4+2√2; the material n41 gate is 6.921693094468808.

Center the box and use u=(x+y)/√2, v=(x−y)/√2. The 4×4 diamond has coordinates u,v∈{−1.5,−.5,.5,1.5}. Each corner holds a staircase of six upright seats. At expanded width w, the facing stair edge is at u=(w−4)/√2 or its symmetric equivalents. The old diamond ends at |u|=2. This gives a translation allowance s=(w−4−2√2)/√2 minus a 2e−6 margin. Split along v=0 and translate each half by s·sign(v) in u. The two 4×2 bodies retain their complete material but change seam registration by 2s=.131893. The top and bottom tips both retract by s/√2, while the side tips extend. No exterior posts are dropped or substituted.

| Arm | Core | Upper gauge | Lower gauge | Physical count |
|---|---|---:|---:|---:|
| Centered control | intact | .632418 | .632418 | 24+16=40 |
| Matched translation | intact, −s | .679050 | .585787 | 24+16=40 |
| Opposed shear | split, −s and +s | .679050 | .679049 | 24+8+8=40 |

The gauges are actual clearance checks at the roof/floor centerlines, not bounds on other entrances. Replacing the roof gauge by a unit produces three overlaps: with the two exterior posts #2 and #8 and the diagonal tip #24. The floor has the symmetric problem. The horizontal distance available between the exterior posts is itself only w−6. Thus a change helping two lips does not beat the matched control at the larger single opening, and does not create 41 seats.

All three hard 40s pass all four pinned local v20 parser routes at worst width 6.921692690553428. The program checks 780 pairs and all walls for each retained unit layout, and 820 pairs for every diagnostic and full-unit attempt. Only the hard 40s are saved as CSV. There is no improvement on n40. For numerical clearance the working width is 7e−7 inside the gate and the center coordinates are expanded by 5e−8 relative plus a 1e−7 translation; unit sizes are not shrunk.

## Can any independent fold or translation of both strips rescue it?

No, within these assumptions:

* The box width lies between the gate and S13 (or a smaller layout padded to the same reference). Use the outward relaxation B=6.926694 as full box width. Maintain the four six-seat exterior staircases registered to their respective walls. Allow each upright independent center offsets ≤.013 in each coordinate and rotations up to 1°.
* Partition the 16 middle units into two regular 4×2 grids. Each grid may be **anywhere, at any bearing**, independently. Even relative to each such rigid placement each unit may deviate by .0005 per center coordinate and .01° in bearing. No seam registration or contact graph is assumed.
* The extra unit may be at any position and angle. We only require its concentric disk of radius .48, so the exclusion holds down to side .96. Corner releases and deformations beyond the two nearly solid strips are not covered.

The following proof works by necessary tests, not by interpreting optimizer failure. Positions are centered in the box.

1. **Exterior proxies.** Each exterior square contains its axis-aligned proxy of half-width .47 at its reference station in the enlarged box, with spare radial margin .005. Indeed (.47+.013+.002501)·(1+π/180)+.005<.5. The .002501 term covers moving the reference walls. Strip tests can already prune against only the 12 inner posts. Disk tests use all 24.
2. **Continuous pose cells.** At resolution n a strip center has a grid spacing 1/n and the angle sectors have length π/(2n). The orientation of the first long axis may be in [0,π/4] by box symmetry and then its center's x nonnegative by 180° inversion. The second long axis is unrestricted in [0,π). Each coordinate lies within ±2.5 by the minimum half-extent 1, even allowing the small unit changes. Start with n=16. The inner proxy is centered at the cell midpoint with the midpoint bearing and half-lengths rounded down from

       a=2−1.50/n−.005,    b=1−2.29/n−.005.

   Every point of this proxy is at least .005 inside every nominal rectangle in the cell: translation uncertainty is ≤1/(√2 n), and the losses from rotation are at most π/(4n) and 2π/(4n) respectively. Both sums fit the stated allowances.
3. **Why seams cannot invalidate pruning.** Each perturbed unit contains the corresponding nominal unit inset by .0008: (.5−.0008)(1+.01π/180)+.0005√2<.5. A disk of radius R=.005 centered at a proxy point lies within its nominal strip and intersects at most two internal seam lines per strip. If two proxies intersect, the shared disk cannot be covered by four seam neighborhoods of half-width .0008: their total area is at most 16R·.0008<πR². Hence real units overlap. One proxy touching a protected exterior proxy or the reduced entrant disk likewise gives a true collision, since those tests reserve the extra .005 margin. A proxy crossing a wall leaves at least half such a disk outside, also too large for the two seam neighborhoods.
4. **Entrant disk.** For k=64 and 128, cover its center domain by k² equal cells. The center lies inside a square of half-width B/2−.48. At each cell center test the smaller radius .48−1.415(B/2−.48)/k−.005−.00001. The .005 reserve addresses seams and .00001 is a rounding guard. Reject a strip pair only when no disk cell can avoid every protected proxy. The tests at different k are separate necessary conditions, not a heuristic search.
5. **Integer replay.** All linear quantities are in units of 10⁻⁷. Sine and cosine tables are individually checked to within one integer unit via rational Taylor bounds after quadrant reduction. SAT faces for the two strips use both sets of normals. Integer downward rounding and a further 10⁻⁵ length guard weaken the collision tests. For example direction errors in a dot product of a displacement bounded by five per coordinate are ≤10⁻⁶; relative sine/cosine errors are under 6×10⁻⁷ including truncation. All projected distances, supports and squared distances fit signed 64-bit arithmetic. Every surviving pair is subdivided into all 8×8 children, with no truncation.

| n | Pairs passing wall, posts and mutual SAT | After 64² disk cells | After 128² disk cells |
|---:|---:|---:|---:|
| 16 | 6,442 | 6,050 | 5,478 |
| 32 | 23,184 | 15,268 | 11,253 |
| 64 | 15,964 | 2,433 | 18 |
| 128 | 0 | 0 | 0 |

An independent 4×2 split is therefore not enough with these corner roles. This conclusion does not require the two measured shears to be locally optimal.

## Replay


Extract `n41_evidence.tar.xz` into `autoresearch/temp8/dotty_1` from G9 first. SHA-256: `63cdad55429bdf2fa4c1de07f6ebf1d8518b0547457e1a71fa9fe0fe7c5f7e62`.

From G9 with the pinned evaluator:

    python -B -m autoresearch.temp8.dotty_1.astra63_strips41.strips autoresearch/temp8/dotty_1/astra63_strips41/replay
    cmp autoresearch/temp8/dotty_1/astra63_strips41/receipt.json autoresearch/temp8/dotty_1/astra63_strips41/replay/receipt.json

The program fixes one thread. Replay takes about 3.4 process CPU seconds here, including all verification. No external layouts, shared board, PR, or upload changes.

