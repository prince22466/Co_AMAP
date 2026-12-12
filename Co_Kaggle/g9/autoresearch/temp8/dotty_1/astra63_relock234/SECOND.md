# Frozen second step, before solving either additional change

First seed binary digest and physical receipt are in first.json; SHA256
e2d0078831dc6dda5a634303dfdccdeb12aefb8d572672a812a9c7a9628e080f.
The .45 screening LP gave a *different dual basis*, hence the incorrect
expected label #13->183 in the preliminary note. The registered +/- .65
window picked #35->148 by the stated pressure/deficit rule. The label
assertion stopped the first call before a treatment LP. It was corrected
to the actual winner, with no change to the .65 rule and no treatment
of the preliminary label. Keep one seed only.

The first new pressure lock, ordered by loaded hops from that transfer,
is #41-46. Use both signed force components. Each oriented pair carries
dual load times the selected normal; subtract the old-face displacement
fixture's reaction on #35-148. Check nodal balance with both pairs of
opposing wall reactions. For each axis trace a directed widest path
through #41-46 (low wall to tail then head to high wall), breaking ties
by fewest hops and ascending labels. Denote the minimum path force b.
All 76 eligible second face moves use this same stage-one geometry.
For each path containing an action pair, score

  b * abs(sin(turn)) / ((1+d_shared)*(1+d_new)),

where d_shared is the fewest path hops from an action endpoint to any
label common to both paths, and d_new to either #41 or #46. Sum across
the paths. Break ties by lower alternate-face deficit and pair index.
An action off both has zero score. The chosen edge need not be common to
both; the distance to the common path is the coordination criterion.

Highest scoring #148-158, x face -> y face, deficit .00534905; nearest
slack #191-209, x face -> y face, deficit .00083498. The latter is not
loaded in this basis. Both receive precisely one extra switch with the
same signed margin, one physical width solve plus the same displacement
tie-break toward the same frozen seed if feasible. No angle changes or
other face changes. Same initial move retained in the no-change control.
One mandatory width subproblem per arm; failure is recorded, not retried.

