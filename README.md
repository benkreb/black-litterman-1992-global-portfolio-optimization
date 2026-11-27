# Global Portfolio Optimization — Black & Litterman (1992)

Fischer Black and Robert Litterman, "Global Portfolio Optimization", _Financial Analysts Journal_ 48(5), September–October 1992, pp. 28–43.
[doi:10.2469/faj.v48.n5.28](https://doi.org/10.2469/faj.v48.n5.28)

**The formula is in the paper; its derivation is not.** The paper was written for practitioners and states the combined expected returns without proving them. This repository does not derive them either. What it does is compute them two independent ways and check that the two agree.

## What the paper says

A mean-variance optimiser is most sensitive to its expected returns, and expected returns are the input a sample estimates worst. Fed sample means, the optimiser produces extreme, unstable portfolios.

Black and Litterman stop taking expected returns from a sample. They start from equilibrium instead. If the market portfolio is the optimal portfolio, the expected returns that make it optimal can be computed backwards from its weights: `Pi = lambda Sigma w_mkt`. This is reverse optimization. An investor who has no views holds the market.

An investor who does have views states each one as a portfolio `P`, a value `Q` and an uncertainty `Omega`: `P mu = Q + epsilon`, `epsilon ~ N(0, Omega)`. Equilibrium is itself treated as uncertain, with covariance `tau Sigma`. The expected returns handed to the optimiser combine the two, each weighted by its precision:

```
mu_BL = [ (tau Sigma)^-1 + P' Omega^-1 P ]^-1 [ (tau Sigma)^-1 Pi + P' Omega^-1 Q ]
```

Because a view enters through the covariance matrix, it moves the returns of every correlated asset a little, and the optimiser is never handed an isolated return to exploit.

## What is implemented

All of it in TypeScript, with no runtime dependencies.

- `market.ts` — a deterministic synthetic market: volatilities from 10 to 25 per cent, one correlation for every pair, and market weights from a single concentration parameter, `w_i ∝ exp(-c i / (n - 1))`. Real market capitalisations are out of scope.
- `reverse.ts` — `Pi = lambda Sigma w` and the unconstrained optimiser `w = (lambda Sigma)^-1 mu`. The optimiser is unconstrained because that is the paper's own setting and the only one in which the loop closes exactly: from `Pi`, it returns `w_mkt`.
- `views.ts` — absolute views (one asset) and relative views (one asset against another), each with its own variance `omega`. `Omega` is diagonal.
- `posterior.ts` — the combined returns two ways:
  - `posteriorDirect`, the formula above with n×n systems, used only for verification;
  - `posterior`, the equivalent Woodbury form `Pi + tau Sigma P' (P tau Sigma P' + Omega)^-1 (Q - P Pi)`, which solves a k×k system for k views. This is the one the interactive figures use.
  - `naiveMeans`, the same views written straight into the expected returns: `Pi` moved to the nearest point that satisfies the views exactly, every other return untouched.
  - `viewShare`, how far a single view moves the result from equilibrium towards the view: 0 is equilibrium, 1 is the view.
- `linalg.ts`, `random.ts` — the linear solver and Cholesky factorisation from the Markowitz (1952) implementation, copied in so this repository stands alone. No matrix is ever inverted explicitly; every inverse in the formulas is a solved system.

### What the measurements say

Six assets, correlation 0.5, concentration 1.5, `lambda = 2.5`, `tau = 0.05`:

- **The loop closes.** Weights rebuilt from `Pi` match `w_mkt` to 3·10⁻¹⁶.
- **The same view, two results.** A view that asset 1 returns 2 points more than equilibrium implies, held with a standard deviation of 2 per cent, moves Black-Litterman's weights 0.44 from equilibrium (L1) and changes only the weight of asset 1. Written straight into the returns, the same view moves the weights 2.01 and pushes two assets below zero. That Black-Litterman leaves the other weights exactly where they were is not explained in this paper; He and Litterman (1999) explain it.
- **Tau and Omega cannot be read apart.** For a single view the share of the way to the view is `tau s / (tau s + omega)`, `s = P Sigma P'`. Plotted against `omega`, every `tau` gives a different curve. Plotted against `omega / tau`, they are one curve. If the uncertainty of the views is chosen proportional to `tau`, `tau` drops out of the result entirely; if it is chosen independently, `tau` changes everything. This is what the long argument in the literature over how to choose `tau` comes down to.
- **Where the numerics actually break.** It is often said that `tau Sigma` becomes ill-conditioned for small `tau`. It does not: scaling a matrix leaves its condition number unchanged, and `cond(10⁻⁶ Sigma) = cond(Sigma)` to ten digits. The real danger is elsewhere. When a view is held with very high confidence (`omega` small next to `tau Sigma`), the `P' Omega^-1 P` term dominates the n×n system in the formula above and the system becomes ill-conditioned. With two views the two forms differ by 3·10⁻¹³ at `omega / tau = 10⁻⁶` and by 1.5·10⁻⁶ at `10⁻¹²`. The Woodbury form solves `P tau Sigma P' + Omega` instead, stays stable, and meets the views to eight digits. A covariance matrix whose condition number exceeds 10¹⁰ is rejected, not repaired.

## What is deliberately left out

- **The derivation of the combined returns.** Neither the paper nor this repository gives it; the formula is checked numerically instead.
- **Why an absolute view changes only one weight**, and the posterior covariance `Sigma + M` as the optimiser's risk input. Both belong to He and Litterman (1999). `M` is computed here and tested for positive definiteness, but the optimiser uses `Sigma`; with `Sigma + M` and no views the weights come out as `w_mkt / (1 + tau)` and the loop no longer closes.
- **Constraints.** A long-only or budget-constrained optimiser would return `w_mkt` from `Pi` only when no constraint binds.
- **Non-diagonal `Omega`**, views on factors, and the choice of `lambda` from a market Sharpe ratio.
- **Real market data, backtests, transaction costs.**

## Verification

- **No views returns equilibrium exactly**, and the weights rebuilt from it are `w_mkt`.
- **The two forms agree.** Property-based, over random markets, `tau` from 10⁻⁶ to 100 and `omega / tau` from 10⁻⁶ to 1000: the Woodbury form and the n×n formula agree to 1e-9. The site runs the same comparison on 1,000 seeded set-ups; the largest relative difference is 7.2·10⁻¹¹.
- **The extreme-confidence regime is pinned by its own test**: there the two forms disagree, and the Woodbury form meets the views to eight digits.
- **Limits.** As `omega` goes to zero the result goes to the view; as it grows, the result returns to equilibrium.
- **A relative view stays local**: a view on two assets leaves the weight of an asset uncorrelated with both unchanged.
- **The posterior covariance `M` is positive definite**, property-based, by Cholesky, and `[(tau Sigma)^-1 + P' Omega^-1 P] M = I`.
- **`tau` does not change the condition number**, and a near-singular `Sigma` is rejected.
- **The naive method swings, Black-Litterman does not**, at the set-up above.

Every check was confirmed to fail when the code it protects is broken on purpose: ten deliberate mutations, ten failures.

```
pnpm install
pnpm test                 # 16 tests
pnpm typecheck
pnpm lint
pnpm example:equilibrium
pnpm example:views
pnpm example:confidence
```

Source comments cite this project's own requirement and plan documents by number, in Turkish; those are not part of this repository.

The interactive version, where the market weights, the view, its confidence and `tau` can be dragged, is at
[berkgunberk.me/en/work/quant-papers/black-litterman-1992](https://berkgunberk.me/en/work/quant-papers/black-litterman-1992).
