# Owned n182: rigorous deletion debt for localized separable rejoin

Independent mathematical complement to the T-287 method calibration.
Only the owned n182 pose slice is parsed; the n156 reference arrangement
remains sealed. No full square poses are fitted or generated, nothing is
submitted, and unresolved relaxed bounds are not candidate counts.

## Physical profile class

Along each axis, move the center via a nondecreasing 1-Lipschitz map
`f(x)=x−u(x)` up to common translation. Equivalently, shortening is
a nonnegative measure with density at most one; it may be shaped
arbitrarily **inside one interval of length at most w per axis**,
and is zero elsewhere. Two axis start positions are completely free.
Narrower supporting intervals can always be placed inside an interval
of length w in the modeled source box. All squares remain genuine
unit squares. A unit is not deleted merely because its original
geometry or even its center intersects a strip.

The input extent is certified inside `[0,W]²`, `W=13.970918`; its
padded wall gaps in each direction sum to less than `4e−6`.
The original tight box is included. A separate ±4e−6 translation
guard covers the choice of source origin. At target side ≤12.977053,
a profile must therefore shorten by at least
`d_min=W−12.977053−4e−6` in each axis. We do **not** limit its total
shortening to the difference at the target, so the certificate also
covers smaller target sides in this profile class.

| Support width max | Allowed bearing changes | Lower deletions | Upper retained | Starts not excluded for 156 |
|---:|---|---:|---:|---:|
| 1.000 | unchanged | 27 | 155 | 0% |
| 1.000 | independent ±0.10° | 27 | 155 | 0% |
| 1.000 | independent ±0.25° | 26 | 156 | 0.78125% |
| 1.025 | unchanged | 25 | 157 | 1.53125% |
| 1.100 | unchanged | 25 | 157 | 1.625% |
| 1.000 | all bearings, inscribed disks only | 25 | 157 | 10.4375% |

“Starts not excluded” is a geometric measure of the union of
unrefuted start-coordinate charts of this particular relaxation.
It is **not** a probability of success. In the unchanged-bearing
w=1.025 case only one chart reaches the weakest bound of 25, with
both starts in about [0.48547,0.64730] in padded coordinates; other
open charts may still have bound 26. At one unit of width, at least
27 originals must be deleted, even with independent ±0.10° pivots:
the model cannot retain the 156 needed from n182. It does not rule
out re-inserting replacements, nonseparable or locally spacing-
expanding motion, large bearing changes, or a full later optimizer.

## Proof representation

Consider an original center gap on one axis, `[x,y]`. Let `A(t)`
be its overlap with a strip `[t,t+w]`. For any profile supported
there, shortening over that gap belongs to
`[max(0,A(t)−(w−d_min)), A(t)]`. The intersection is unimodal
as a function of t; extrema over an interval of starts follow from
its endpoints and the projection of x onto that interval. Subtract
the shortening from the old gap, with the old sign preserved.
This gives a rigorous rectangular interval for the two moved
relative coordinates. Independent coordinate intervals only relax
the true coupled profiles.

For each pair and each physical separating axis, maximize its
absolute projected displacement over the interval endpoints.
Its required support is `(1+|cos Δ|+|sin Δ|)/2`. When each
bearing may shift independently by θ, inflate projection by
`sin θ` times the maximum absolute nominal tangential projection.
For required support take the minimum over `Δ±2θ` using endpoints
and any crossed quadrant cusp. Thus neither a selected edge normal
nor an assumed immutable contact is imposed. If all orientations
are allowed instead, an upper bound on center distance below one
is already impossible by the open radius-.5 disks. A tile is also
forbidden when its possible endpoint range cannot meet an outer
wall's physical support, with the guard above.

A chart conflict means its two labels cannot coexist over the
entire continuous strip-start chart. Every clique of size s costs
s−1 deletions, and the archived cliques are vertex-disjoint and
disjoint from mandatory wall deletions. The small number of cases
using exact graph cover are verified by an independent vertex-cover
recurrence on audited conflict arcs, not solver status. The
rectangle partition covers all starts, including shared boundaries,
and admits motion profiles of arbitrary continuous shape, not just
a sampled straight ramp.

## Replay

From `Co_Kaggle/g9`:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m autoresearch.temp8.dotty_1.ultra_182_profile_bound.bound autoresearch/temp8/dotty_1/ultra_182_profile_bound
python -m autoresearch.temp8.dotty_1.ultra_182_profile_bound.audit autoresearch/temp8/dotty_1/ultra_182_profile_bound
```

The audit reconstructs integer profile ranges, derives directed trig
bounds at 55 interval digits, checks signed SAT or disk disjunctions
using 36-digit directed fixed-point coefficients and an additional
1e−8 numerical guard, and independently verifies chart coverage and
mandatory deletion counts. It imports no production bounds code.
The sealed input is the frozen S13 file hash and pinned v20 notebook
hash. No external packing geometry is used.

## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xJf autoresearch/temp8/dotty_1/check_0743/strip-profile-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `dfcf50bcb317954fe6edf25cd62b0896d08cb4b82577dbba6c4f152a3617df26`.
