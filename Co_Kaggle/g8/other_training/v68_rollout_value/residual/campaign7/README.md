# Campaign 7 — direct optimization of a learned repeated score correction

Large recorded menu streams are stored in checked gzip parts. From the project root run `python residual/campaign7/unpack_artifacts.py` before using data links or reproducing calibration. See [artifact manifest](artifacts.json).

**Research only.** This is a separate policy optimization experiment,
not an additional first-action return training label or a claim that
C6 passed its safety/long-return acceptance gate. The original controller
and competition submission remain unchanged.

## Why this experiment is different

C6 verified transferable local thermal *contrast* forecasting, but its
randomized single-action alternatives rarely offer material safe
long-horizon gains. A repeatedly invoked learned ranking can exploit
feedback interactions that a sufficient per-action guard excludes.
The objective now belongs to an explicitly executed **feedback policy
sequence** over 24 five-minute ticks (two hours), independently recomputing
each legal native menu and the causal features from its own branch state.
Never assign the whole-window return to the first chosen action.

Use the frozen C6 factual component-prediction representation as a
shared low-dimensional direction, not a city policy. Its train-only
projection/whitening and radius are learned from development only.
The score correction is bounded by the native within-menu cost spread
and centered on the finite reference candidate. Reuse V68's original
candidate generation, transition forecasts, robust finite legality,
fallback/emergency path, reference/minimum-gain gate and stable tie by
native candidate index. At exact zero coefficients return the
already-selected V68 candidate; test the native selection equation
independently, and require a full exact no-change fork replay.

## Prospectively frozen bounded phases

See [manifest](manifest.tsv). All case/day/station combinations are new
versus C2–6. Four stock development gradient windows use independent
layouts1/2/4/7 and different dates and weather stations; two additional
development line-search windows use separate known generated layouts
701/702 (never previous held-out data). Four untouched blind windows
cover a stock known-layout/new-city case, stock unseen-layout/known-city
and unseen-both cases, and official generated seed903/Minneapolis,
previously geometry-only generated but never simulated. Seed903 is chosen
among pre-generated, unused geometries without outcomes. Future dates,
room IDs, building/city IDs and realized occupancy never enter the
policy score.

1. **Native-only short census** of the four gradient case exact prefixes
   through their fixed two-hour intervention windows. Passive menu
   records only (causal encoded inputs/projection, finite native costs,
   native chosen index, original gate and physical request aliases), with
   no objective/outcome accessed by perturbation calibration. Select a
   bounded symmetric coefficient magnitude by observed native decision
   disagreement, not by measured reward. Exact zero/native action
   parity independently verified; no blind census.
2. **Gradient phase:** on exactly those four case-days, reset from the
   same simulator configuration/random seed and exact census prefix,
   fork before the first action of the fixed window, then evaluate
   zero and ±epsilon along each of the two frozen directions. Native
   parent remains unchanged. Each branch executes its own policy at every
   normal decision in the 24-tick window, then reverts to V68 until
   next-day 10:05 fixed cutoff. Preserve every arm/noop, actual first-action
   differences, subsequent causal state differences, raw measured
   component/energy/room safety and actual next-opening-hour evidence.
3. **Line phase:** use only the completed development gradient results
   to fit a bounded shared trust-region step; evaluate zero and
   prespecified half/full learned coefficient on the two fresh generated
   development layouts. Strict measured aggregate joint resource
   reductions, no greater weighted discomfort, no worse occupied room
   cold/hot counts or worst excursions throughout and at verified
   next opening, and material headroom on at least two development
   layouts required to proceed. No blind results can select a step.
4. **Blind phase only after accepted policy frozen:** four untouched
   manifest case-days, exact native parent and zero/no-change arm plus
   one frozen shared policy. No changing the coefficients, guard,
   window or data after blind outputs. Report actual resource/comfort
   differences and all noops. Without qualifying line-stage evidence,
   stop before blind. Do not equate this local-window result with a
   full competition controller gain; that needs separate paired 8,640-tick
   evaluations on fresh buildings/weather.

Only a short native census adds work before direct search. Full
gradient uses four independent native parents + four perturbation arms
+ explicit zero controls per case, line uses two parents + zero +
half/full arm per case, conditional blind uses four parents + zero +
frozen arm. At most ~15k simulator ticks plus short census, bounded
CPU workers and one official generated geometry at once; no new
simulator work started without root review.

## Receipt meaning

All rewards are actual measured pinned local competition simulator
outcomes: weighted energy cost, carbon, discomfort; raw electric + gas
kWh separately; full and first-opening-hour cold/hot occupied room
steps and worst excursions. Report absolute cumulative differences and
normalized loss when the matched incumbent denominator is nonzero.
A zero/empty denominator means unknown normalized change, not discarded
arm. Every direct choice change relative to own-state V68 is counted;
actual emitted gateway command divergence from matched native parent
is recorded separately during and after intervention. Native state
effects may continue after the intervention ends; subsequent actions
are V68's own feedback, not hardcoded continuation.
