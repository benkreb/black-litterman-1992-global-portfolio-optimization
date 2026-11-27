/**
 * Confidence and tau.
 *
 * For a single view the posterior covers a share tau s / (tau s + omega) of
 * the way from equilibrium to the view, s = P Sigma P'. Against the view's
 * uncertainty omega the curves for different tau stand apart; against
 * omega / tau they are one curve. Then the numerical point: the page's n x n
 * equation and the Woodbury form agree until confidence gets extreme.
 */
import {
  absoluteView,
  buildMarket,
  impliedReturns,
  posterior,
  posteriorDirect,
  relativeView,
  viewShare,
} from '../src/index';

const RISK_AVERSION = 2.5;
const TAUS = [0.01, 0.05, 0.25, 1];
const market = buildMarket({ assets: 6, correlation: 0.5, concentration: 1.5 });
const implied = impliedReturns(market.covariance, market.weights, RISK_AVERSION);
const viewWith = (omega: number) => absoluteView(6, 0, (implied[0] ?? 0) + 0.02, omega);
const share = (tau: number, omega: number) => {
  const post = posterior(market.covariance, implied, [viewWith(omega)], tau);
  return post === null ? Number.NaN : viewShare(viewWith(omega), implied, post.means);
};
const header = (label: string) =>
  { console.log([label, ...TAUS.map((tau) => `tau ${String(tau)}`)].map((c) => c.padStart(12)).join('')); };

console.log('Share of the way to the view, against the view\'s standard deviation');
header('sd');
for (const sd of [0.001, 0.01, 0.02, 0.05, 0.2]) {
  console.log([`${(sd * 100).toFixed(1)}%`, ...TAUS.map((tau) => share(tau, sd * sd).toFixed(3))].map((c) => c.padStart(12)).join(''));
}

console.log('\nThe same, against omega / tau: every column is the same');
header('omega/tau');
for (const ratio of [1e-4, 1e-2, 1, 100]) {
  console.log([String(ratio), ...TAUS.map((tau) => share(tau, ratio * tau).toFixed(3))].map((c) => c.padStart(12)).join(''));
}

// Two views, so the n x n system carries a rank-2 term of size 1/omega.
const twoViews = (omega: number) => [
  absoluteView(6, 0, 0.09, omega),
  relativeView(6, 1, 5, -0.01, 2 * omega),
];
console.log('\nThe n x n equation against the Woodbury form, two views, relative difference in mu_BL');
console.log(['tau', 'omega', 'omega/tau', 'difference'].map((c) => c.padStart(12)).join(''));
for (const [tau, omega] of [
  [0.05, 4e-4],
  [1, 1e-6],
  [100, 1e-4],
  [100, 1e-8],
  [100, 1e-10],
] as const) {
  const woodbury = posterior(market.covariance, implied, twoViews(omega), tau)?.means ?? [];
  const direct = posteriorDirect(market.covariance, implied, twoViews(omega), tau) ?? [];
  const norm = Math.max(...woodbury.map(Math.abs));
  const diff = Math.max(...woodbury.map((value, i) => Math.abs(value - (direct[i] ?? Number.NaN)))) / norm;
  console.log(
    [String(tau), omega.toExponential(0), (omega / tau).toExponential(0), diff.toExponential(1)]
      .map((c) => c.padStart(12))
      .join(''),
  );
}
