# Bridge: from the pre-training Jacobian spectrum to the training-time optimizing profile

NeuralNetSpectrum analyzes an architecture **before training**: the singular
value distribution of the input–output Jacobian, dynamical isometry, edge of
chaos. That spectrum tells you whether gradients can *propagate* at
initialization. It does not, by itself, tell you how the network will *optimize*
once gradient descent starts.

This note connects the two. The training-time story is developed in a sibling
project, [NNoptimizer](https://github.com/lbrunswic/nnoptimizer)
(`docs/theory/00_optimizing_profile.md`); here we state the bridge.

---

## Two spectra, one network

| | NeuralNetSpectrum (this repo) | NNoptimizer |
|---|---|---|
| Object | input–output **Jacobian** `J = d f / d x` | loss **Hessian** `H = d^2 L / d theta^2` |
| Variable of differentiation | inputs / activations | parameters |
| Question | can signal/gradient propagate at init? | how does GD move once it starts? |
| Key statistic | singular values of `J` (isometry) | eigenvalues of `H` (sharpness) |
| Regime | pre-training, static | training-time, dynamic |

The link is the gradient. For a loss `L = ell(f(x; theta), y)`, the parameter
gradient is `grad_theta L = J_theta^T r` with `r = d ell / d f` and
`J_theta = d f / d theta`, and the Gauss–Newton part of the Hessian is

```
H_GN = J_theta^T (d^2 ell / d f^2) J_theta.
```

So the **Hessian spectrum that NNoptimizer schedules against is built from the
parameter-Jacobian that NeuralNetSpectrum's free-probability machinery already
knows how to reason about.** A poorly conditioned Jacobian at init — the failure
NeuralNetSpectrum flags — is exactly what produces a wide, ill-conditioned
Hessian spectrum, i.e. a large gap between the flat (stable) and sharp (unstable)
directions of the optimizing profile.

---

## Why this matters for the optimizing profile

NNoptimizer splits the Hessian spectrum at the stability threshold
`alpha(eta) = 2/eta` into a slow, deterministic **stable** subspace and a fast,
stochastic **unstable** one, and schedules the learning rate to keep the
stability threshold a margin above the measured convergence front. The *shape* of
the Hessian spectrum sets how hard that scheduling problem is:

- **Well-conditioned (isometric) init** → a compact Hessian spectrum → few
  strongly-unstable outliers → the convergence front sweeps the spectrum quickly
  and the learning rate can stay large longer.
- **Ill-conditioned init** (vanishing/exploding Jacobian singular values, low
  dynamical isometry score) → a Hessian spectrum spanning many orders of
  magnitude → a large permanently-unstable band at any usable `eta`, a slow
  front, and a schedule forced to anneal aggressively.

In other words, NeuralNetSpectrum predicts, *before a single step*, how benign or
pathological the training-time optimizing profile will be. The pre-training
spectral report is a prior on the Hessian spectrum that drives the schedule.

---

## Practical loop

1. **Before training** — use NeuralNetSpectrum to check isometry and fix
   initialization / architecture so the Jacobian spectrum is well conditioned.
2. **During training** — use NNoptimizer to read the Hessian spectrum via
   Hessian-vector products, decompose into stable/unstable directions, and set
   the learning rate from the convergence front (the (SCHED) rule).

The first shapes the spectrum; the second navigates it.

---

### See also

- `docs/theory/00_overview.md`, `docs/theory/01_dynamical_isometry.md` (this repo)
- NNoptimizer `docs/theory/00_optimizing_profile.md` — the stable/unstable
  decomposition and the (SCHED) learning-rate schedule in full.
