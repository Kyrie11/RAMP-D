# Partial supervision and time-unrolled response

The frozen factual model is unchanged. The start-time adapter now offers an
interval-average CDF and a sampled-prefix censor loss. The output does not
represent physical acceleration onset. Conditional motion evidence generated
from a declared response model is restricted to that model domain.

`joint_response_reference` propagates per-world controller/readback, current
hypothesized awareness, queue eligibility, unit-step movement, exact affine
resource contact, and subsequent observation. No actual selected future is
available to the response head. Hypothesized private signals are not public
input. This is a **compliant**, four-actor, piecewise affine, zero-disturbance
model; it excludes late/violating response and does not prove complete support.
The direct age baseline remains preferred over the MLP for free rollout. A
single conditional trajectory per hypothesis is not a calibrated learned joint
mode distribution. The 216-run factorial data are not independent real scenes.

`derived_supervision` separates actual sampled displacement, logged signal
change, and sampled crosswalk/footprint contact. Gaps are unknown, not absence;
static resource geometry is not permission, future births are unmodelled and
sampled contact is not swept clearance. All raw geometry/signal rows are
review-only until public inputs and source authorization are connected.

`SoftWorldBelief` now fails closed on unrepresentable posterior weights while
retaining compatible hard support; `marginal_time` avoids all-impossible
logsumexp gradients. The map plotter can stream selected raw manifest records;
no historical inventory file is necessary. No formal labels are enabled.

New outputs under reports/phase7bc_supervision. See external runbook for all
commands and gates. Native and simulator verification remain required.
