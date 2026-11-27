/**
 * The same view two ways.
 *
 * Black-Litterman blends the view with equilibrium through the covariance
 * matrix. The naive method writes the view straight into the expected
 * returns: it moves Pi to the nearest point that satisfies the view exactly,
 * leaving every other return where it was. Both are handed to the same
 * unconstrained optimiser; the L1 distance of the weights from equilibrium is
 * printed for each.
 */
import {
  absoluteView,
  buildMarket,
  impliedReturns,
  naiveMeans,
  optimalWeights,
  posterior,
  relativeView,
  type View,
} from '../src/index';

const RISK_AVERSION = 2.5;
const TAU = 0.05;
const market = buildMarket({ assets: 6, correlation: 0.5, concentration: 1.5 });
const implied = impliedReturns(market.covariance, market.weights, RISK_AVERSION);
const weightsFor = (means: readonly number[] | null) =>
  means === null ? null : optimalWeights(market.covariance, means, RISK_AVERSION);
const shift = (weights: readonly number[]) =>
  weights.reduce((sum, w, i) => sum + Math.abs(w - (market.weights[i] ?? 0)), 0);

function compare(title: string, view: View): void {
  const bl = weightsFor(posterior(market.covariance, implied, [view], TAU)?.means ?? null) ?? [];
  const naive = weightsFor(naiveMeans(implied, [view])) ?? [];
  console.log(title);
  console.log(['', ...market.weights.map((_, i) => `asset ${String(i + 1)}`), 'L1 shift'].map((c) => c.padStart(10)).join(''));
  for (const [name, weights] of [
    ['equilib.', market.weights],
    ['BL', bl],
    ['naive', naive],
  ] as const) {
    const tail = name === 'equilib.' ? '-' : shift(weights).toFixed(2);
    console.log([name, ...weights.map((w) => w.toFixed(3)), tail].map((c) => c.padStart(10)).join(''));
  }
  console.log();
}

const p0 = implied[0] ?? 0;
compare(
  'Absolute view: asset 1 returns 2 points more than equilibrium implies (uncertainty 2%)',
  absoluteView(6, 0, p0 + 0.02, 0.02 ** 2),
);
compare(
  'Relative view: asset 1 beats asset 2 by 2 points more than equilibrium implies (uncertainty 2%)',
  relativeView(6, 0, 1, p0 - (implied[1] ?? 0) + 0.02, 0.02 ** 2),
);
compare(
  'Bolder view: asset 1 returns 4 points more, held with uncertainty 1%',
  absoluteView(6, 0, p0 + 0.04, 0.01 ** 2),
);
