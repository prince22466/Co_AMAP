# Alternating handedness does not add the extra seat

At W=10.908 an upright strip fits ten, and both a constant positive
tilt and a period-two mirrored tilt fit eleven at **the same centers**.
With the fixed 90 uprights this is **100 / 101 / 101**, not an
advantage for alternation. Eleven is also an upper bound for the
alternating strip below, even without fixed angles, pitch or heights.

## Matched construction

Use [0,W]² with H=1.908. In the region y≥H take the 10×9 upright grid
[i,i+1] × [H+j,H+j+1], i=0…9, j=0…8. All changes are confined below
y=H. An upright strip has capacity ten: the line y=H/2 meets the
interior of every upright square and ten fit side by side.

Set c=21/29, s=20/29, g=c+s and θ with cosine c and sine s. For
i=0…10 use x=g/2+.945i and y alternating g/2, H−g/2. All support
boxes clear the walls since g<H and g+9.45<W. Nonneighbors have
horizontal separation at least 1.89>g. Write z=H−g.

* In the mirrored strip, even indices have bearing +θ and odd −θ.
  The adjacent center projection on the first tile's nearly horizontal
  axis is .945c+zs. It exceeds the support sum
  (1+cos(2θ)+sin(2θ))/2=cg.
* At uniform +θ, rising pairs use that projection and descending
  pairs use .945s+zc on the other axis. Both exceed 1.

The two tilted strips are thus valid with identical wall and center
conditions. The all-positive strip is a witness, not a global maximum
for constant-bearing layouts.

## Spacing lemma for the alternating strip

Sort by center x. Require every consecutive pair to admit opposite
folded bearings θ and −φ with θ,φ in [0,π/4], after reflection if
needed. The two magnitudes may vary independently at each pair.
Set p=.908, d=1/√2, and g(t)=cos t+sin t. Suppose |Δx|≤p.
By the walls |Δy|≤z=H−(g(θ)+g(φ))/2≤H−1=p. On either axis of
the θ square the absolute center projection is at most
p cos θ+z sin θ. The required separating distance minus this bound is

    F(θ,φ) = (1+g(θ+φ))/2 − p cos θ − z sin θ.

This uses g on the full interval [0,π/2]. The expression is concave
in φ: the only nonlinear φ terms are positive multiples of g(θ+φ)
and g(φ), or zero. Check the two endpoints.

1. For φ=0, set u=tan(θ/2) in [0,√2−1] ⊂ [0,.415].
   Multiplying F by (1+u²)² gives

       .092 − .816u + u²(3 − 2.816u + .908u²).

   The parenthesis decreases on this interval and exceeds 1.95
   even at .415. Replacing it by 1.95 gives a positive quadratic
   of negative discriminant.
2. For φ=π/4, the derivative with respect to θ is

       (p−d)sin θ − (H−d)cos θ + (cos 2θ + sin 2θ)/2
       ≤ (p−H+1)d = 0.

   Indeed p>d, sin θ≤d≤cos θ and the last term is at most d.
   Thus F≥F(π/4,π/4)=2−d(p+H)>0.

Exchange θ and φ for the other tile's axes. No separating axis
exists, so every adjacent x spacing exceeds p. Twelve units would
need width greater than 1+11p=10.988 including the two end insets.
This excludes twelve in this strip family only, not a nonalternating
sequence, a change to the held rows, or unrestricted square packing.

## Scalar context and replay

S13 spans are 10.904821012320367 for n108 and 10.949289580943372
for n109. It already fits 108. A hypothetical 109 at W+0.000001
would gain about .003955 directly. There is no such offer here.

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json
    python check.py ../../../s13_scalar_spans_only.csv | cmp - receipt.json

The standard-library replay verifies rational strip supports, all
55 pair tests per tilted arm, the arithmetic margins and optionally
the pinned scalar source. The continuous lemma is proved above;
no real layouts, fit, competition parser or export are used.
