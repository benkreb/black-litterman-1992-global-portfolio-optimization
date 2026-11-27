import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import { solve } from '../src/linalg';
import { cholesky } from '../src/random';
import {
  absoluteView,
  buildMarket,
  conditionNumber,
  impliedReturns,
  naiveMeans,
  optimalWeights,
  posterior,
  posteriorDirect,
  relativeView,
  viewShare,
  type View,
} from '../src/index';

/**
 * PRD 09 §6 — DOGRULAMA, ve plan 09'un olcumleri.
 *
 *   1. Gorus yokken posterior TAM OLARAK Π (modelin temel kontrolu).
 *   2. Reverse optimization dongusu kapaniyor.
 *   3. Ω → 0'da Pμ_BL = Q; Ω → ∞'da posterior Π'ye donuyor.
 *   4. Goreli gorus, korelasyonsuz bir ucuncu varligin agirligini degistirmiyor.
 *   5. Posterior kovaryans pozitif tanimli.
 *
 * Ek olarak: posterior'un iki bagimsiz formu (sayfadaki n×n denklem ve
 * Woodbury'nin k×k formu) ayni sonucu veriyor (plan 09 §2.3).
 */

const marketArb = fc.record({
  assets: fc.integer({ min: 3, max: 8 }),
  correlation: fc.double({ min: 0, max: 0.9, noNaN: true }),
  concentration: fc.double({ min: 0, max: 3, noNaN: true }),
});

const close = (a: readonly number[], b: readonly number[], tolerance: number) =>
  a.every(
    (value, i) => Math.abs(value - (b[i] ?? NaN)) <= tolerance * Math.max(1, Math.abs(value)),
  );

describe('§6 madde 1 — gorus yokken posterior Π', () => {
  it('rastgele piyasalarda tam esit (property)', () => {
    fc.assert(
      fc.property(marketArb, fc.double({ min: 1e-4, max: 10, noNaN: true }), (params, tau) => {
        const market = buildMarket(params);
        const implied = impliedReturns(market.covariance, market.weights, 2.5);
        const post = posterior(market.covariance, implied, [], tau);
        expect(post?.means).toEqual(implied);
      }),
      { numRuns: 200 },
    );
  });

  it('sayfadaki formda da gorus yokken Π (sistem cozumuyle, 1e-12)', () => {
    const market = buildMarket({ assets: 6, correlation: 0.5, concentration: 1.5 });
    const implied = impliedReturns(market.covariance, market.weights, 2.5);
    const direct = posteriorDirect(market.covariance, implied, [], 0.05);
    expect(direct).not.toBeNull();
    expect(close(direct ?? [], implied, 1e-12)).toBe(true);
  });
});

describe('§6 madde 2 — reverse optimization dongusu', () => {
  it('Π ile optimize edince piyasa agirliklari geri geliyor (property)', () => {
    fc.assert(
      fc.property(marketArb, fc.double({ min: 0.5, max: 10, noNaN: true }), (params, lambda) => {
        const market = buildMarket(params);
        const implied = impliedReturns(market.covariance, market.weights, lambda);
        const back = optimalWeights(market.covariance, implied, lambda);
        expect(close(back ?? [], market.weights, 1e-10)).toBe(true);
      }),
      { numRuns: 200 },
    );
  });

  it('piyasa agirliklari degisince ima edilen getiriler degisiyor', () => {
    const flat = buildMarket({ assets: 6, correlation: 0.5, concentration: 0 });
    const steep = buildMarket({ assets: 6, correlation: 0.5, concentration: 3 });
    const a = impliedReturns(flat.covariance, flat.weights, 2.5);
    const b = impliedReturns(steep.covariance, steep.weights, 2.5);
    expect(close(a, b, 1e-6)).toBe(false);
  });
});

describe('§6 madde 3 — limitler', () => {
  const market = buildMarket({ assets: 6, correlation: 0.5, concentration: 1.5 });
  const implied = impliedReturns(market.covariance, market.weights, 2.5);

  it('Ω → 0: posterior gorusu tam karsiliyor', () => {
    for (const view of [absoluteView(6, 2, 0.08, 1e-14), relativeView(6, 0, 3, 0.03, 1e-14)]) {
      const post = posterior(market.covariance, implied, [view], 0.05);
      expect(viewShare(view, implied, post?.means ?? [])).toBeCloseTo(1, 8);
    }
  });

  it('Ω → ∞: posterior Π ye donuyor', () => {
    const post = posterior(market.covariance, implied, [absoluteView(6, 2, 0.08, 1e12)], 0.05);
    expect(close(post?.means ?? [], implied, 1e-10)).toBe(true);
  });

  it('pay τs/(τs+ω); ω/τ ayni kaldikca τ dan bagimsiz (Figur 3)', () => {
    const base = absoluteView(6, 2, 0.08, 0);
    const s = market.covariance[2]?.[2] ?? 0;
    for (const tau of [0.01, 0.05, 1]) {
      for (const ratio of [1e-3, 0.1, 10]) {
        const view: View = { ...base, uncertainty: ratio * tau };
        const post = posterior(market.covariance, implied, [view], tau);
        const share = viewShare(view, implied, post?.means ?? []);
        expect(share).toBeCloseTo(s / (s + ratio), 12);
      }
    }
  });
});

describe('§6 madde 4 — goreli gorusun yerelligi', () => {
  it('A ve B uzerine gorus, korelasyonsuz C nin agirligini degistirmiyor', () => {
    // Blok kosegen Σ: 0 ve 1 korelasyonlu, 2 ikisiyle de korelasyonsuz.
    const covariance = [
      [0.04, 0.018, 0],
      [0.018, 0.09, 0],
      [0, 0, 0.0625],
    ];
    const weights = [0.5, 0.3, 0.2];
    const implied = impliedReturns(covariance, weights, 2.5);
    const view = relativeView(3, 0, 1, (implied[0] ?? 0) - (implied[1] ?? 0) + 0.03, 0.0004);
    const post = posterior(covariance, implied, [view], 0.05);
    const after = optimalWeights(covariance, post?.means ?? [], 2.5) ?? [];
    expect(after[2]).toBeCloseTo(0.2, 14);
    expect(Math.abs((after[0] ?? 0) - 0.5)).toBeGreaterThan(0.01);
  });
});

describe('§6 madde 5 — posterior kovaryans', () => {
  it('pozitif tanimli (property)', () => {
    fc.assert(
      fc.property(
        marketArb,
        fc.double({ min: 1e-3, max: 2, noNaN: true }),
        fc.double({ min: 1e-6, max: 1, noNaN: true }),
        (params, tau, omega) => {
          const market = buildMarket(params);
          const implied = impliedReturns(market.covariance, market.weights, 2.5);
          const views = [
            absoluteView(params.assets, 0, 0.1, omega),
            relativeView(params.assets, 1, 2, 0.02, omega),
          ];
          const post = posterior(market.covariance, implied, views, tau);
          expect(post).not.toBeNull();
          expect(cholesky(post?.covariance ?? [])).not.toBeNull();
        },
      ),
      { numRuns: 200 },
    );
  });
});

describe('§6 madde 5 — M tanimin kendisi', () => {
  /*
    Pozitif tanimlilik tek basina zayif: isareti ters bir duzeltme de pozitif
    tanimli kalabiliyor (mutasyon testi gosterdi). M = [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹
    oldugu icin [(τΣ)⁻¹ + PᵀΩ⁻¹P] · M birim matris vermeli.
  */
  it('[(τΣ)⁻¹ + PᵀΩ⁻¹P] · M = I', () => {
    const market = buildMarket({ assets: 5, correlation: 0.4, concentration: 1 });
    const implied = impliedReturns(market.covariance, market.weights, 2.5);
    const tau = 0.05;
    const views = [absoluteView(5, 0, 0.1, 0.001), relativeView(5, 1, 3, 0.02, 0.002)];
    const m = posterior(market.covariance, implied, views, tau)?.covariance ?? [];
    // (τΣ)⁻¹ sutun sutun; ardindan PᵀΩ⁻¹P eklenir.
    const n = 5;
    const priorInverse = Array.from(
      { length: n },
      (_, j) =>
        solve(
          market.covariance.map((row) => row.map((value) => value * tau)),
          Array.from({ length: n }, (_, i) => (i === j ? 1 : 0)),
        ) ?? [],
    );
    const a = Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (_, j) => {
        let value = priorInverse[j]?.[i] ?? 0;
        for (const view of views) {
          value += ((view.pick[i] ?? 0) * (view.pick[j] ?? 0)) / view.uncertainty;
        }
        return value;
      }),
    );
    for (let i = 0; i < n; i += 1) {
      for (let j = 0; j < n; j += 1) {
        const product = (a[i] ?? []).reduce((sum, value, k) => sum + value * (m[k]?.[j] ?? 0), 0);
        expect(product).toBeCloseTo(i === j ? 1 : 0, 8);
      }
    }
  });
});

describe('plan 09 §2.3 — iki bagimsiz form', () => {
  /*
    Iyi kosullu rejimde (ω/τ ≥ 1e-6) iki form 1e-9 icinde ayni. Altinda
    sayfadaki n×n denklem bozuluyor: (τΣ)⁻¹ + PᵀΩ⁻¹P matrisinde Ω⁻¹ terimi
    baskin ve sistem kotu kosullu. Woodbury formu orada da kararli (asagidaki
    test). PRD §5.1'in endisesi buydu, ama yeri τ'nun kucuklugu degil, Ω'nin
    τΣ'ya gore kucuklugu (plan 09 §2.2).
  */
  it('Woodbury formu sayfadaki denklemle ayni (property)', () => {
    fc.assert(
      fc.property(
        marketArb,
        fc.double({ min: 1e-6, max: 100, noNaN: true }),
        fc.double({ min: 1e-6, max: 1e3, noNaN: true }),
        (params, tau, ratio) => {
          const omega = ratio * tau;
          const market = buildMarket(params);
          const implied = impliedReturns(market.covariance, market.weights, 2.5);
          const views = [
            absoluteView(params.assets, 0, 0.09, omega),
            relativeView(params.assets, 1, params.assets - 1, -0.01, omega * 2),
          ];
          const a = posterior(market.covariance, implied, views, tau)?.means ?? [];
          const b = posteriorDirect(market.covariance, implied, views, tau) ?? [];
          expect(close(a, b, 1e-9)).toBe(true);
        },
      ),
      { numRuns: 300 },
    );
  });

  it('cok yuksek guvende sayfadaki form bozuluyor, Woodbury gorusu tam karsiliyor', () => {
    const market = buildMarket({ assets: 3, correlation: 0, concentration: 0 });
    const implied = impliedReturns(market.covariance, market.weights, 2.5);
    const views = [absoluteView(3, 0, 0.09, 1e-10), relativeView(3, 1, 2, -0.01, 2e-10)];
    const woodbury = posterior(market.covariance, implied, views, 100)?.means ?? [];
    const direct = posteriorDirect(market.covariance, implied, views, 100) ?? [];
    // Iki form ayni degil: fark sayisal, sayfadaki formun kosulundan.
    expect(close(woodbury, direct, 1e-9)).toBe(false);
    // Woodbury gorusleri ω'nun izin verdigi kadar karsiliyor.
    expect(woodbury[0]).toBeCloseTo(0.09, 8);
    expect((woodbury[1] ?? 0) - (woodbury[2] ?? 0)).toBeCloseTo(-0.01, 8);
  });
});

describe('plan 09 §2.2 / §2.4', () => {
  it('cond(τΣ) = cond(Σ): τ kosul sayisini degistirmiyor', () => {
    const market = buildMarket({ assets: 6, correlation: 0.7, concentration: 1 });
    const scaled = market.covariance.map((row) => row.map((value) => value * 1e-6));
    expect(conditionNumber(scaled) / conditionNumber(market.covariance)).toBeCloseTo(1, 10);
  });

  it('esigi asan Σ reddediliyor, sessizce duzeltilmiyor', () => {
    const singular = [
      [0.04, 0.04],
      [0.04, 0.04 + 1e-14],
    ];
    expect(posterior(singular, [0.02, 0.02], [], 0.05)).toBeNull();
  });

  it('ayni gorus: naif yol savruluyor, Black-Litterman olculu', () => {
    const market = buildMarket({ assets: 6, correlation: 0.5, concentration: 1.5 });
    const implied = impliedReturns(market.covariance, market.weights, 2.5);
    const view = absoluteView(6, 0, (implied[0] ?? 0) + 0.02, 0.02 ** 2);
    const shift = (means: number[] | null) =>
      (optimalWeights(market.covariance, means ?? [], 2.5) ?? []).reduce(
        (sum, value, i) => sum + Math.abs(value - (market.weights[i] ?? 0)),
        0,
      );
    const bl = shift(posterior(market.covariance, implied, [view], 0.05)?.means ?? null);
    const naive = shift(naiveMeans(implied, [view]));
    expect(naive).toBeGreaterThan(3 * bl);
  });

  it('mutlak gorus BL de yalnizca o varligin agirligini degistiriyor', () => {
    const market = buildMarket({ assets: 6, correlation: 0.5, concentration: 1.5 });
    const implied = impliedReturns(market.covariance, market.weights, 2.5);
    const view = absoluteView(6, 3, (implied[3] ?? 0) + 0.02, 0.02 ** 2);
    const after =
      optimalWeights(
        market.covariance,
        posterior(market.covariance, implied, [view], 0.05)?.means ?? [],
        2.5,
      ) ?? [];
    after.forEach((value, i) => {
      if (i === 3) expect(Math.abs(value - (market.weights[i] ?? 0))).toBeGreaterThan(0.01);
      else expect(value).toBeCloseTo(market.weights[i] ?? NaN, 12);
    });
  });
});
