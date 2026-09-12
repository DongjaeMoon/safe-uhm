# Safe-UHM mathematics

## What comes from original UHM

Let the UHM flow model generate a future state `s_hat_N` and a continuation
mask `m_t,N`. With the target actor action
`a_hat_N = pi^-(s_hat_N)`, original UHM trains the reward critic with

```text
y_R = r_t + m_t,N [A_N r_hat(s_hat_N)
                    + B_N min_e Q_R,e^-(s_hat_N, a_hat_N)].
```

For UHM's sampled horizon, `delta = gamma (1 - 1/h)` and the winsorized
horizon limit is `L`. The coefficients used in the implementation are

```text
A_N = 1[N < L] delta / (1 - delta)
B_N = 1[N < L] (gamma - delta) / (1 - delta)
      + 1[N = L] gamma.
```

The flow model, horizon sampling, coefficients, scalar reward model, target
actor, and twin-min reward aggregation are original UHM behavior.

## Safe-UHM extension

Safe-UHM adds an action-conditional immediate-cost model `c_hat(s,a)` and two
cost critics. The cost heads always keep the channel axis:

```text
c_hat: [batch, cost_dim]
Q_C:   [2, batch, cost_dim].
```

Using the same `s_hat_N`, `a_hat_N`, mask, and coefficients as the reward
path, the UHM-native cost target is

```text
y_C = c_t + m_t,N [A_N c_hat(s_hat_N, a_hat_N)
                    + B_N max_e Q_C,e^-(s_hat_N, a_hat_N)].
```

The maximum over the two cost heads is the conservative counterpart of the
reward-side minimum. Both cost heads regress the same channel-preserving
target.

For actor actions `a_pi = pi(s)`, define the predicted conservative cost and
normalized violation per channel as

```text
q_C(s,a_pi) = max_e Q_C,e(s,a_pi)
g_i          = ReLU(q_C,i - d_i) / max(d_i, epsilon).
```

Safe-UHM appends the safety term to the unchanged normalized reward and
behavior-cloning terms:

```text
L_actor = L_UHM_actor + E_s [sum_i lambda_i g_i].
```

Each multiplier is nonnegative by construction,
`lambda_i = softplus(z_i)`. The separate dual update uses the signed
normalized residual so that a multiplier can increase above budget and
decrease below it:

```text
L_dual = -sum_i lambda_i stopgrad(
             E_s[(q_C,i(s,pi(s)) - d_i) / max(d_i, epsilon)]).
```

Gradient descent on `L_dual` is dual ascent with respect to the constraint.
The ReLU is deliberately a primal actor choice; it is not applied to the
signed dual residual.

## Budget and termination boundary

The DSRL official metric is undiscounted episodic cost. The critic predicts a
discounted continuing action value. The benchmark adapter therefore treats
the internal threshold as a CASE-B diagnostic mapping, not an exact
equivalence. True terminals have mask zero; time-limit truncations retain
bootstrap and must preserve the pre-reset successor observation. These
benchmark semantics are explicit in `benchmarks/dsrl/cost_semantics.py` and
do not alter the core agent.
