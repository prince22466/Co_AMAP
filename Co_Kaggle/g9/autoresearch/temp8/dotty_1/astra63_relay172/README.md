# n172 final pilot: carry the lower bearing one row farther

**Stop: 171 hard units, no 172 or score gain.** The intervening row can pass pressure from #15 to #20 instead of #17. This removes #17 from the contacts that would overlap a full square, but it does not pay for the extra pitch. The control with the same anchor reset and no handoff is better.

## One change and why

The source is the local sector172 trial, specifically its saved 171, label map and diagnostic #108 position. Only the n172 S13 rows supply its reference wall registrations. Both inputs and the local evaluator are hash-pinned. No other count or external coordinates were used.

The old +/- .04 sector with bearings 43.56 degrees had a measured .96961 gauge and a proved ceiling below .970 at the gate. The pressure on #108 is not just a local aperture issue. It comes from #45 via #1,5,9,15 and continues through #17 toward #158, with side feedback through #10 and #83 against #70. The old far stop #129 also contacts #138, whose seat was high by .03545.

I restacked the #138 column and #18 row against their walls, squared up #66/#67/#93, and tightened the #91, #131 and #150 stops. #14 can slide along the new shelf. #129 and both carriers use the folded bearing b just inside the largest root of the transverse lock through #60,7,11,15,111. These are shared changes. Specifically b = atan2(w-12,w-11) + acos(3/hypot(w-11,w-12)) minus .00002 degrees.

The treatment then transfers the **entire** #83,10,108 row from +b to -b so #15 and #108 have parallel faces. #3 and #6 align to -b as well, avoiding a second mixed corner feeding #11. This relocates the mixed interface to #83→13 and #108→20, freeing #17. The held control leaves the #83,10,108 row on +b and keeps #3 and #6 at their source angles. All 49 diagonal centers including the diagnostic gauge and #14 may translate simultaneously by .15 per coordinate from their registered starts. For this one prescription a signed-face LP sets positions, not an unrestricted fit. It uses the best aligned starting SAT normal for each near pair; the final analytic obstruction below does not depend on LP infeasibility or even these center boxes.

## Physical result

| Width check | Arm | Actual hard count | Worst four-route span | Additional gauge (not counted) | Worst gap with an actual unit instead |
|---|---|---:|---:|---:|---:|
| Gate | held | 171 | 13.609689231574263 | .983599629 | -.00859247 |
| Gate | handoff | 171 | 13.609689231574263 | .982359258 | -.00924233 |
| Near source | held | 171 | 13.614688231724234 | .999993177 | -.00000342 |
| Near source | handoff | 171 | 13.614688231724234 | .999610066 | -.00020014 |

The register/angle reset improves the **gauge** at the gate, not the count. The signed handoff loses .00124037 against the reset alone. The relay gate unit overlaps #10, #11, #14, #15 and #20, versus all six in control (#17 too). #20 now imposes the strongest interference. The near-source trial is simply the other endpoint check, not a second fit or a claimed improvement.

Each saved CSV contains only the 171 hard unit squares. Center spacing was expanded by 3e-8 relative plus a 1e-7 wall translation, with no change to any unit side. The diagnostic gauge side is its LP value less 1e-7. All 14,535 retained pairs have SAT gap >2.99e-8 and wall gap >1.14e-7. Each full-unit attempt and each gauge check projects all four polygon corners for all 14,706 pairs and both wall coordinates. The full-unit attempts fail and were not saved or sent to scoring as valid candidates. All four 171 objects pass the pinned v20 decimal, Python, pandas default and pandas round-trip routes. This is not a better n171 result.

## Why this signed handoff cannot work at another common bearing

At the gate the relay's gauge is **at least .98235925, strictly below .98240** under the following supporting paths; even up to incumbent width it is below .99963. The lower values are the hard physical witnesses with the diagnostic gauge; the upper bounds concern this signed contact family only. They let centers move without the LP's .15 boxes and allow either longitudinal face at BOTH new mixed junctions. No upper bound is claimed for arbitrary orientations, alternate transverse paths or the held arm.

Let c=cos b, s=sin b, h=(c+s)/2, a=2cs, d=c²−s², H=a+d, k=(1+H)/2, 0≤b≤45°. The left grain has normals u=(s,c), v=(c,−s), and the right grain U=(c,s), V=(s,−c). Thus U = a u+d v, u = a U−d V. Use these symbols for signed projections, e.g. u108. Define

    l = .5s+1.5c+4.5+h
    r = (w−1.5)c+(w−.5)s−10−h−H/2
    X = 2+h
    B = 2.5s−(w−5.5)c+2.5+h

Use the upright stops #45=(.5,1.5), #158=(w−1.5,w−.5), #70 x=1.5, #93=(2.5,w−5.5), #60=(1.5,w−7.5), #111=(w−8.5,3.5), or downstream registers making the following inequalities tighter. If #108 has side 1−e, the necessary projections from the measured paths are:

* v: #60→7→11→15→111 requires (w−11)c+(w−12)s≥3.
* u: #45→1→5→9→15→108 requires u108≥l−e/2.
* x: #70→83 requires x83≥X. v: #83→10→108 requires v108≥v83+2−e/2.
* V: #93→13→17→20 gives V13≥B−2 and V20≥B.
* U: #13→16→21→26→33→36→38→39→41→42→158 and #20→23→24→30→33→36→38→39→41→42→158 give U13,U20≤r+k. All these supports are checked against the actual nominal relay LP outputs in receipt.json.

There are just three cases to rule out for the paired mixed links:

1. Both use U. U83≤r, hence v83=2c x83−U83≥2cX−r. Also U108≤r+He/2. Substitution would require **D1 = a l + d(2cX+2) − (1+d)r − He ≤ 0**. At the gate's selected bearing the root 1−D1(e=0)/H is .98235935809, agreeing with the measured LP to <3e-10.
2. #108→20 uses u, regardless of #83. Then u20≥l+k−e but u20≤a(r+k)−d B, requiring **D2 = l+k−e−a(r+k)+d B ≤ 0**.
3. #108→20 uses U, #83→13 uses u. Then u83≤M=a(r+k)−d(B−2)−k, so v83≥(X−s M)/c. This requires **D3 = D1+d((X−s M)/c−(2cX−r)) ≤ 0**.

All three deficits are smallest at the largest allowed w: r increases and B decreases with w, and in case 3 the r from the old v83 expression cancels. Increasing e relaxes every inequality. At w=13.609689854, e=.01760, and separately w=13.614689854, e=.00037 (both widths rounded outward), the transverse condition fails above t=tan(b/2)=.39992 or .40624 respectively, with its derivative checked there. Below those cuts, substitute c=(1−t²)/(1+t²), s=2t/(1+t²), clear positive denominators, and transform each polynomial to Bernstein form over [0,cut]. Every coefficient is strictly positive in exact rational arithmetic, so all three cases fail. The exact coefficient lists and transverse residues are in receipt.json. The proof uses a subset of the constraints, so even discarding #14 entirely or moving the unused seats cannot rescue this handoff while the specified paths remain.

## Replay

From G9 with the pinned evaluator:

    python -B -m autoresearch.temp8.dotty_1.astra63_relay172.relay autoresearch/temp8/dotty_1/astra63_relay172/replay
    cmp autoresearch/temp8/dotty_1/astra63_relay172/receipt.json autoresearch/temp8/dotty_1/astra63_relay172/replay/receipt.json

One thread throughout. The retained replay uses four tiny fixed signed-face LPs; the separate proof uses no optimizer. The program and its verifier run in less than two process CPU seconds here, well under the 150-second solver cap. No fit escalation, candidate merge, upload, or board change.


## Restore the checked evidence

From G9, first extract both `autoresearch/temp8/dotty_1/n172_final.tar.xz` and the preceding `n172_evidence.tar.xz` to `autoresearch/temp8/dotty_1`. Final archive SHA-256: `64cc86a67f927ec7a07ae3439b6dca6882f1f859ea18be0b0d910ce92d0d8048`.
