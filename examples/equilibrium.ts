/**
 * Reverse optimization and the closed loop.
 *
 * The market weights give the implied returns Pi = lambda Sigma w_mkt. Handing
 * those returns to the unconstrained optimiser gives back the market weights;
 * the largest gap is floating-point noise.
 */
import { buildMarket, impliedReturns, optimalWeights } from '../src/index';

const RISK_AVERSION = 2.5;

for (const concentration of [0, 1.5, 4]) {
  const market = buildMarket({ assets: 6, correlation: 0.5, concentration });
  const implied = impliedReturns(market.covariance, market.weights, RISK_AVERSION);
  const rebuilt = optimalWeights(market.covariance, implied, RISK_AVERSION) ?? [];
  const gap = Math.max(...market.weights.map((w, i) => Math.abs(w - (rebuilt[i] ?? Number.NaN))));

  console.log(`concentration ${String(concentration)}  (6 assets, rho 0.5, lambda ${String(RISK_AVERSION)})`);
  console.log(['asset', 'volatility', 'w_mkt', 'implied Pi', 'rebuilt w'].map((c) => c.padStart(12)).join(''));
  market.weights.forEach((weight, i) => {
    console.log(
      [
        String(i + 1),
        `${((market.volatilities[i] ?? 0) * 100).toFixed(1)}%`,
        weight.toFixed(4),
        `${((implied[i] ?? 0) * 100).toFixed(2)}%`,
        (rebuilt[i] ?? Number.NaN).toFixed(4),
      ]
        .map((c) => c.padStart(12))
        .join(''),
    );
  });
  console.log(`largest gap between w_mkt and rebuilt weights: ${gap.toExponential(1)}\n`);
}
