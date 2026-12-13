# From the critic target to the code

## What changes in the learner

The final benchmark compares the original one-step TD target with a UHM target inside BCQ-Lag and BEAR-Lag. Both reward and cost critics use the selected target type. The actor, behavior constraint, and safety penalty follow the host learner in both conditions.

Open the corresponding baseline and variant side by side. The changes add the UHM mixin and dispatch the two critic updates to it when UHM is enabled.

| Learner | Baseline | UHM variant |
| --- | --- | --- |
| BCQ-Lag | [bcq_lag.py](../agents/bcq_lag.py) | [bcq_lag_uhm.py](../agents/bcq_lag_uhm.py) |
| BEAR-Lag | [bear_lag.py](../agents/bear_lag.py) | [bear_lag_uhm.py](../agents/bear_lag_uhm.py) |

## Future-state target

Each model learns to sample a state at a requested horizon $N$, conditioned on the current state and first action. For $N=1$, the observed successor supplies the training example. For larger horizons, the target flow samples the remaining displacement from the observed successor, using an action from the corresponding critic's backup rule. Flow matching trains the model on these examples.

For signal $g$ (reward or cost), the critic target is

$$
y_g = g_t + m_g\left[A_N \widehat{g}(\widehat{s},\widehat{a}) +
B_N \overline{Q}_g(\widehat{s},\widehat{a})\right].
$$

The first term is the observed signal. The signal model predicts the immediate reward or cost at the sampled endpoint, and the target critic estimates the continuation value from that endpoint. The reward channel uses the predicted survival mask $m_g$. The cost channel retains OSRL's continuing backup. The two channels use separate flows and their own best-of-$K$ backup action selection.

The horizon schedule and coefficients are in [horizon_parameters and backup_coefficients](../agents/osrl_uhm.py#L15). Endpoint sampling, the signal prediction, and the critic update are in [uhm_critic_loss](../agents/osrl_uhm.py#L113).

## What the evaluations measure

The policy benchmark reports undiscounted episode reward and cost for each trained policy. The cost-budget metric checks the mean episode cost over 40 development resets. The learned cost critic estimates a discounted quantity under its backup rule.

The critic-accuracy experiment uses one frozen PointGoal BEAR-Lag policy. For each of eight fixed state-action starts, 64 simulator continuations estimate its discounted value. The saved prediction and reference at each start allow the RMSE to be recomputed for each critic seed. [Per-start predictions](evidence/POINTGOAL_VALUE_ROOTS.csv) · [RMSE by seed](evidence/POSTER_BUDGET20_Q.csv)

## Implementation limitations

The published benchmark preserves the code used to generate the historical runs. In the multi-step displacement composition, two normalized displacements each subtract the one-step mean. Denormalization adds that mean back once, leaving a mean-dependent offset in the idealized endpoint before clipping. [Endpoint composition](../agents/osrl_uhm.py#L132) · [Audited source hashes](../RELEASE_MANIFEST.json)

The fixed-policy result measures accuracy on a small development portfolio. The policy experiment compares feasibility and return on fixed development resets, with budgets selected after exploratory runs. These two experiments address different questions about the critics and the trained policies.
