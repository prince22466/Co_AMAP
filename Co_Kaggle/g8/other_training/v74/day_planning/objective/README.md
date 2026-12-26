# Day-value and delayed counterfactual recovery pilot (FIT research)

**Two different questions.** Does changing only the objective improve a candidate
the existing controller can emit? If a predictor is allowed to start service,
what happens after it hands control back? Neither a good forecast nor a
lower surrogate objective proves lower simulator loss.

### A. Whole-day terminal value (independent of candidate generation)

Baseline: exact V74 positive-gain hurdle, SHA
`fc9c3764d29e400d46b7c1b93d84b92e0323c19497baf16eab2b4bd9efb90fe9`.
A bounded intervention grants just **the first working day after two complete
matching-day public records**. The scorer acts only if V72 is supported,
the building has complete room mapping and the tank safety path is unblocked.

For each future slot of the next 24 hours it estimates historical room share
of occupied people using the *distribution*, not a predicted winning room:
`E[N_room]/observed past building total`. Signed expected thermal regret
combines that share with the direction and severity of past room temperatures
outside the comfort band at the corresponding clock. The soft gradient uses
a conservative linear slope floor near the 5-K transition; it is not the exact
official derivative there. A nonnegative two-node room/slab impulse response,
from V71's online envelope and slab couplings, discounts each future slot,
then sums to a terminal value gradient. Each legal action's two uncertainty
corners' fitted end temperatures are compared with the reference action; the
gradient prices that difference. Native fan/compressor/pump/gas, tariff,
carbon and short-horizon comfort charges remain. No new plant action, new
vacancy, oracle schedule or future weather. Native safety masks still apply.

This continuation estimator is a **model assumption**, not an action-conditioned
causal effect: it cannot anticipate all future HVAC responses which pay back,
reverse, or amplify the initial temperature change. Completed temperature/PMF
days are paired by recency, not building or room IDs. It is not a production
controller or a full optimization over all HVAC schedules.

### B. Single-opening policy-choice counterfactuals

Reference: exact V74 joint R3 (`9ec676c9…`). Intervention: the rooms track's
action-generating first-room opener (`5163f170…`), gated to its first day
with a positive supported thermal opportunity. It uses adaptive V72 room-count
PMFs to propose actual standby service before arrival. The *entire arm* is
the treatment, not each changed downstream tick. After the treatment day no
further opener decisions are permitted. Tanks, rooms, corrective commands and
adaptive estimates evolve freely on the real simulator. The base is the same
deterministic scenario without the intervention. For eight cases positive-gain
hurdle and R3 were independently byte-identical on command, observation and
reward streams (as well as occupancy timeline); the non-identical Fairbanks
case needs a dedicated exact R3 replay.

One causal context per treated opening may be paired with whole-policy
return: hot/cold thermal deficit, inferred opening mass, observed outdoor
temperature, response uncertainty and share of opportunity rooms. The
preregistered learner requires enough independent changed and previously
safe/beneficial training branches in each leave-one-climate-out fold. A
9-day × 288-step rollout does **not** make one intervention 2,592 independent
labels. No future-derived feature enters the notebook. We report the exact
restricted hindsight best over either complete arm per FIT case, labelled
nondeployable, not an upper bound on untested controls.

### Verification and interpretation

`build.py` / `build_dose.py` build and compile the notebooks from SHA-pinned
parents. `run.sh` / `rundose.sh` call the actual simulator notebook class
loader and `get_action(obs)`, validate every action, real reward decomposition,
room-order and occupancy-clock identity, prior selected commands, and actual
tank-command integrity. Paired action and observation prefix must be identical.
`summarize.py` recomputes room tails, full and segmented losses. It compares
the treatment day with the next opening and 24/48-hour rebound. See accompanying
protocols; `test_value.py` tests sensitivity sign, clock continuity, history-only
features and safety fallback. All cases generated training buildings with
previously inspected climates, **not an independent test, leaderboard result or
guarantee on other buildings**. Experiment labels are available only after
the action in the outside evaluator. Do not publish private room traces,
configurations, timestep receipts, or raw labels. Only summary JSONs and generic
source belong in a handoff.

For a portable rerun, set the paths documented in `reproduce.sh` and pass e.g. `tr-count01 tr-count04 tr-count05 tr-count07`; authoritative local FIT data are not redistributed.

### C. Is the value estimator useful *inside* the opener?

Predeclared four-case follow-up after stage A/B: take the exact one-opening
proposal from B and add A's terminal risk margin only on that same causal
zero-headcount opportunity. Matched B is the comparison that isolates the
benefit of **ranking**, while exact R3 measures complete-policy effects.
This is selection on prior development evidence, not an untouched holdout.

### Verified results for A and B

| First eligible day only; full 9-day FIT outcome vs its own matched reference | Loss | Energy | Carbon | Discomfort | Strict passes |
|---|---:|---:|---:|---:|---:|
| A: price 24-hour thermal terminal state inside existing hurdle dispatch menus | +0.07398% | +0.11993% | +0.03872% | +0.07093% | 0/9 |
| B: allow the first PMF-guided opening plan to issue a physical action (vs R3) | −0.60157% | +0.01208% | −0.00921% | −3.41509% | 0/9 |

Each comparison: nine already-known buildings, 23,328 steps per arm.
A: five exact ties, four worse, 1,781 changed commands. On three changed
buildings the first changed actuator was 370, 425 or 690 minutes *after*
occupancy. On the fourth, it changed 10 minutes before arrival but removing
0.000289 summed normalized discomfort through the first occupied 15 minutes
cost 0.009515 in added energy+carbon. Even granting perfect case selection
could not make A beat native on these nine.

B: five lower losses, one higher, three exact ties, no new >2-K occupied
crossings. Full nine-day mean loss on the two Singapore cases with an action
improved 3.11% and 2.98%; nevertheless worst occupied room-tick deterioration
was 0.067 K and 0.053 K respectively. In Fairbanks 01 the decision switched
sign with endpoint: +0.854% through the first 15 minutes of occupancy, −0.763%
through the first hour, −0.119% over nine days. In Phoenix 04 the worst
occupied deterioration occurred 55.2 hours after switching the plan off.
The best hypothetical selector between B and R3 per building would save at
most 0.61386% of whole-period loss, or zero under all strict gates. This is
**not** a bound for plans used on multiple days or different actions.
All leave-climate-out return fits abstained: four non-noop training pairs
per held climate, zero training examples that met all benefit and tail
requirements. No weights selected; no independent qualification.

**C result:** on the four primary FIT cases (10,368 steps per arm), C vs B
changed emitted actions in just Singapore 07: 449 differing actions including
downstream feedback. Across all four: loss −0.002029%, energy +0.004411%,
carbon +0.000615%, discomfort −0.023962%. In that one building 21 strict
tail comparisons worsened vs B (largest occupied tick +0.04346 K).
C vs R3: loss −0.67421%, E +0.01714%, C −0.01753%, D −4.0240%, no strict
passes. Nearly all of that four-case improvement came from the opener B;
do not credit its effect to the incremental value model C. No mode or
trained weights promoted. Priority is better *actions* with paired delayed
outcomes, and an action set with demonstrated strictly safe positives;
not a finer tuning of the same dispatch score.
