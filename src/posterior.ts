import { solve } from './linalg';
import type { Posterior, View } from './types';

/**
 * PRD 09 §3 — Black-Litterman birlesimi.
 *
 *   μ_BL = [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹ [(τΣ)⁻¹Π + PᵀΩ⁻¹Q]
 *
 * IKI BAGIMSIZ FORM. Sayfadaki denklem n×n'lik iki sistem istiyor. Woodbury
 * ozdesligi ayni sonucu k×k'lik tek bir sistemle veriyor (k gorus sayisi):
 *
 *   μ_BL = Π + τΣPᵀ (PτΣPᵀ + Ω)⁻¹ (Q − PΠ)
 *   M    = τΣ − τΣPᵀ (PτΣPᵀ + Ω)⁻¹ PτΣ
 *
 * Figurler ikinci formu kullaniyor; birinci form dogrulamada ona karsi
 * olculuyor (plan 09 §2.3). Iki yol ortak satir paylasmiyor.
 *
 * Hicbir yerde ters matris kurulmuyor; sistemler cozuluyor (PRD §5.1).
 *
 * KOSUL SAYISI (PRD §5.1, plan 09 §2.2). PRD "τΣ kucuk τ'da kotu kosullu"
 * diyor; dogru degil, bir matrisi skalerle carpmak kosul sayisini
 * degistirmez: cond(τΣ) = cond(Σ). Gercek tehlike Σ'nin kendisinin
 * tekillige yaklasmasi (yuksek ρ). Esigi asan Σ reddediliyor; sessiz
 * duzeltme yok.
 */

export const CONDITION_LIMIT = 1e10;

type Matrix = readonly (readonly number[])[];

function scale(matrix: Matrix, factor: number): number[][] {
  return matrix.map((row) => row.map((value) => value * factor));
}

function multiply(a: Matrix, b: Matrix): number[][] {
  const columns = b[0]?.length ?? 0;
  return a.map((row) =>
    Array.from({ length: columns }, (_, j) =>
      row.reduce((sum, value, k) => sum + value * (b[k]?.[j] ?? 0), 0),
    ),
  );
}

function transpose(matrix: Matrix): number[][] {
  const columns = matrix[0]?.length ?? 0;
  return Array.from({ length: columns }, (_, j) => matrix.map((row) => row[j] ?? 0));
}

function matVec(matrix: Matrix, vector: readonly number[]): number[] {
  return matrix.map((row) => row.reduce((sum, value, j) => sum + value * (vector[j] ?? 0), 0));
}

/** `A X = B`, B'nin her sutunu icin ayri sistem. Tekilse `null`. */
function solveColumns(a: Matrix, b: Matrix): number[][] | null {
  const columns = b[0]?.length ?? 0;
  const result: number[][] = a.map(() => Array.from({ length: columns }, () => 0));
  for (let j = 0; j < columns; j += 1) {
    const column = solve(
      a,
      b.map((row) => row[j] ?? 0),
    );
    if (column === null) return null;
    column.forEach((value, i) => {
      const row = result[i];
      if (row !== undefined) row[j] = value;
    });
  }
  return result;
}

function identity(size: number): number[][] {
  return Array.from({ length: size }, (_, i) =>
    Array.from({ length: size }, (_, j) => (i === j ? 1 : 0)),
  );
}

function norm1(matrix: Matrix): number {
  const columns = matrix[0]?.length ?? 0;
  let best = 0;
  for (let j = 0; j < columns; j += 1) {
    best = Math.max(
      best,
      matrix.reduce((sum, row) => sum + Math.abs(row[j] ?? 0), 0),
    );
  }
  return best;
}

/** 1-normunda kosul sayisi, `‖A‖₁‖A⁻¹‖₁`. Tekilse sonsuz. */
export function conditionNumber(matrix: Matrix): number {
  const inverse = solveColumns(matrix, identity(matrix.length));
  return inverse === null ? Number.POSITIVE_INFINITY : norm1(matrix) * norm1(inverse);
}

function viewMatrices(views: readonly View[]): { p: number[][]; q: number[]; omega: number[] } {
  return {
    p: views.map((view) => [...view.pick]),
    q: views.map((view) => view.value),
    omega: views.map((view) => view.uncertainty),
  };
}

/**
 * Woodbury formu; figurler bunu kullaniyor. Gorus yoksa sistem bos ve
 * sonuc TAM OLARAK Π (§6 birincil): ustune eklenecek terim yok.
 */
export function posterior(
  covariance: Matrix,
  implied: readonly number[],
  views: readonly View[],
  tau: number,
): Posterior | null {
  // PRD §5.1 — kotu kosullu Σ reddedilir, sessizce duzeltilmez. Esik Σ
  // uzerinde: τ ile carpmak kosul sayisini degistirmez (plan 09 §2.2).
  if (conditionNumber(covariance) > CONDITION_LIMIT) return null;
  const prior = scale(covariance, tau);
  if (views.length === 0) {
    return { means: [...implied], covariance: prior };
  }
  const { p, q, omega } = viewMatrices(views);
  const priorPt = multiply(prior, transpose(p)); // τΣPᵀ, n×k
  const inner = multiply(p, priorPt).map((row, i) =>
    row.map((value, j) => value + (i === j ? (omega[i] ?? 0) : 0)),
  ); // PτΣPᵀ + Ω, k×k
  const surprise = q.map((value, i) => value - (matVec(p, implied)[i] ?? 0));
  const weights = solve(inner, surprise);
  const gain = solveColumns(inner, transpose(priorPt)); // (PτΣPᵀ+Ω)⁻¹ PτΣ, k×n
  if (weights === null || gain === null) return null;

  return {
    means: implied.map((value, i) => value + (matVec(priorPt, weights)[i] ?? 0)),
    covariance: prior.map((row, i) =>
      row.map((value, j) => value - (multiply(priorPt, gain)[i]?.[j] ?? 0)),
    ),
  };
}

/** Sayfadaki denklemin kendisi, n×n sistemlerle. Yalnizca dogrulama icin. */
export function posteriorDirect(
  covariance: Matrix,
  implied: readonly number[],
  views: readonly View[],
  tau: number,
): number[] | null {
  const prior = scale(covariance, tau);
  const n = covariance.length;
  const priorInverse = solveColumns(prior, identity(n)); // (τΣ)⁻¹
  const priorTerm = solve(prior, implied); // (τΣ)⁻¹Π
  if (priorInverse === null || priorTerm === null) return null;

  const a = priorInverse.map((row) => [...row]);
  const b = [...priorTerm];
  for (const view of views) {
    for (let i = 0; i < n; i += 1) {
      b[i] = (b[i] ?? 0) + ((view.pick[i] ?? 0) * view.value) / view.uncertainty;
      for (let j = 0; j < n; j += 1) {
        const row = a[i];
        if (row !== undefined) {
          row[j] = (row[j] ?? 0) + ((view.pick[i] ?? 0) * (view.pick[j] ?? 0)) / view.uncertainty;
        }
      }
    }
  }
  return solve(a, b);
}

/**
 * PRD 09 §4.2 — ayni gorusu DOGRUDAN μ olarak vermek.
 *
 * Π, gorusu tam olarak saglayan en yakin noktaya tasiniyor:
 * `μ = Π + Pᵀ(PPᵀ)⁻¹(Q − PΠ)`. Mutlak bir gorus yalnizca o varligin
 * getirisini degistiriyor; korelasyonlu varliklarin getirilerine dokunmuyor.
 * Black-Litterman ise ayni gorusu Σ uzerinden butun varliklara yayiyor. Fark
 * agirliklarda goruluyor.
 */
export function naiveMeans(implied: readonly number[], views: readonly View[]): number[] | null {
  if (views.length === 0) return [...implied];
  const { p, q } = viewMatrices(views);
  const inner = multiply(p, transpose(p));
  const surprise = q.map((value, i) => value - (matVec(p, implied)[i] ?? 0));
  const shift = solve(inner, surprise);
  if (shift === null) return null;
  const adjustment = matVec(transpose(p), shift);
  return implied.map((value, i) => value + (adjustment[i] ?? 0));
}

/**
 * Tek bir gorus icin posterior'un goruse ne kadar yaklastigi:
 * `(Pμ_BL − PΠ) / (Q − PΠ)`. 0 denge, 1 gorusun kendisi (Figur 3).
 */
export function viewShare(
  view: View,
  implied: readonly number[],
  means: readonly number[],
): number {
  const dot = (vector: readonly number[]) =>
    view.pick.reduce((sum, value, i) => sum + value * (vector[i] ?? 0), 0);
  const gap = view.value - dot(implied);
  return gap === 0 ? 0 : (dot(means) - dot(implied)) / gap;
}
