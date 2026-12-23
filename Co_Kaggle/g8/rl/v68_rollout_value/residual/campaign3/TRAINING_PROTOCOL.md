# Predeclared material-joint listwise softmax with learned room pooling

Train the decision itself from native paired returns, not a manually written
policy or a prediction of V68's own score. At each sampled state the options
are the actual V68 incumbent (zero paired change) and the captured feasible
distinct challengers. The training label is the candidate with the lowest
actual total normalized loss **among material joint qualifiers** (energy cost
and carbon lower, discomfort not higher, total saving at least 0.1%). If no
candidate qualifies, the target is incumbent. This is a supervised listwise
choice probability, not a calibrated physical cost or a deployed RL policy.

Use a shared model, no city/layout/room IDs. Train-only normalization and a
nonnegative coefficient on original native score delta form a listwise prior
(incumbent logit fixed at zero). Grid alternatives: prior-only, regularized
linear global residual, and regularized global residual with a four-unit
learned permutation-invariant room encoder. The encoder transforms each valid
room with a shared tanh map, pools both mean and smooth maximum
(log-mean-exp), and learns a residual logit from those pooled outputs. Rooms
are ragged and masked; room index/order cannot alter a prediction. Inputs
are native present estimates and candidate-projected first-step corners,
not measured future room temperatures or true occupancy. State/command room
arrays use raw current state plus incumbent command and challenger-minus-
incumbent derived contrasts. No manual chosen-room rule.

**Loss:** case-balanced/state-balanced listwise cross-entropy against the
material joint oracle class. Give positive states additional weight equal to
actual best qualifying savings divided by the development mean positive
saving; no positive states means equal weights. Normalize weights to the
number of states. Learn all numerical weights with regularized optimization.
Predeclared L2 penalties 1, 10, 40, 160, and prior-only with no residual.
No fixed city/building-specific correction; no new candidate templates.

**Split and selection:** crossed development folds hold out a layout/city
cell and exclude every case sharing either validation layout or city from
fit. Each state stays intact. For each learned model, use OOF top-challenger
logit versus incumbent as the confidence score. Train-only cross-layout
support uses standardized global context plus mean standardized valid room
features, comparing second closest distinct layout in the same regime;
radius is the largest observed development cross-layout analogue distance.
Choose a confidence threshold from OOF top margins (plus zero and
abstention, and below smallest if needed). Require zero actual nonqualifying
OOF choices and qualifying gains across at least two layouts; maximize
compliant savings. If none qualifies, abstain. Select architectures by
compliant OOF savings then OOF oracle cross-entropy, favoring simpler and
stronger regularized models on ties. The resulting confidence selection is
not a calibrated safety guarantee. Report top-logit ranking independently of
abstention and final physically hard safety gates.

**Evidence:** reuse inspected campaign2 only as a global-feature prototype
(no room arrays, descriptive not external validation). Campaign3 is a new
locked prospective panel with separate dates and room inputs. Freeze the
complete fit cohort before reading held-out outcomes. No architecture,
threshold or weight selection on holdout. Compare original raw rank over the
same sampled candidates, native prior, global/pooled listwise decisions,
incumbent and actual joint oracle. Report aggregate actual E/C/discomfort and
loss, by-layout/city cohorts, qualification precision, and oracle correctness.
Require real nonzero joint gains across unseen layouts and later next-opening
and full 8,640-step paired evaluations before controller promotion.

For interpretability, freeze each architecture family's separately selected
development model and cutoff alongside the overall development-selected
model. Report those heldout ablations separately, **not** to select a new
winner after reading test results.
