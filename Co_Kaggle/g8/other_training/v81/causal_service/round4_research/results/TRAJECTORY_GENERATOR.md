# Learned action trajectory candidate system: research prototype

The existing reverse-engineering archive contains many complete command/loss paths, including both successes and failures. The objective here is to learn a **distribution of candidate action sequences**, not a direct timestamp-to-command model or another deterministic thermal equation.

## Candidate representation

Each four-step (20-minute) motif expresses an edit to a proposed incumbent trajectory, including the AHU run transition, supply-temperature/pressure/recirculation edits, and room damper edits. Rooms are ranked by incumbent service and observed temperature, and the room-edit profile interpolates to the room count. AHUs are ranked by current service/temperature. The shared-AHU version uses the same local motif generator for each group and assembles native, joint, and local alternatives. This permits variable group counts in the generator. The prototype's metadata adapter is specific to the development data; production must map actual actuator indices and support all building shapes, heating regimes, and plant constraints before use.

## Context and learning

Include public cyclic hour, weekday, relative scheduled opening/closing, current aggregate headcount and its past 15-/60-minute change, current/soon comfort mode, observed room temperature distribution, current candidate airflow and AHU operating mode. Do not rely on fixed clock rules such as "15:00 means everyone leaves". Similar timing contexts should retrieve different patterns when actual headcount or thermal state changes. State can be adapted with the building's own causal public reading and command history. Day/room/building IDs are not action labels.

Both favorable and unfavorable historical windows are included. Historical loss is available only in offline training. The query accepts only public current/historical state and an incumbent proposed command sequence. Retrieval ranks nearby measured examples, preserving diverse exact motifs instead of averaging incompatible off/on commands. Native zero-edit is always a candidate. The shared-AHU version proposes local and coordinated alternatives at a bounded candidate count.

## Evaluation and limitations

The archive's first two days and selected source families are used for training; final day and disjoint families are held out. The experiment measures **coverage of historical action edits**, comparing the closest candidate to a retrospectively successful held-out sequence versus native zero-edit and equal-budget repeated first-step edits. This is not a causal controlled comparison: full trajectories may have different incoming thermal states, even at the same timestamp. Some archived actions were generated with hindsight. Their outcomes cannot leak into a live query. Do not report the coverage improvement as lower physical loss.

The next implementation milestone is to generate a diverse menu from real public state and a proposed native continuation, run legal/thermal/recovery safety screening, then use exact matched-state branches to label the actual loss of each candidate plus common 30–180 minute continuation. Train the ranker on those causal comparisons, holding out full buildings/climates and source trajectories. For online updating, use matured factual thermal outcomes (not simulator loss or hidden occupancy); reject unsupported actions and enforce the native fallback. In particular, do not deploy the current retrieval code: it has not yet been integrated into the closed-loop actor or independently evaluated for legal action combinations beyond numeric clipping.
