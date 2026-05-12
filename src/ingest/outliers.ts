/**
 * Outlier detection per item group (brief §Outlier Detection).
 *
 * Runs all three methods at CSV ingest time, per (PROJ_ID, ITEM_NO) group,
 * before embedding. Each method catches different edge cases; flags are
 * OR-merged, and each flag's `methods` array records which detectors fired.
 *
 *  - IQR (n >= 3): values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR].
 *    Robust on larger groups (4+ bidders) and right-skewed distributions.
 *
 *  - MAD: |price - median| / MAD > 2.5. Skipped when MAD === 0 (a degenerate
 *    distribution where >=50% of bids equal the median — division would be
 *    undefined and every nonzero deviation would trivially flag). Robust on
 *    small samples (2-3 bidders).
 *
 *  - Ratio-to-min: price / min > 3. Domain-readable; no distribution
 *    assumption. NOTE — the brief's snippet has a typo here
 *    (`const minPrice = prices`, which assigns the whole array). The intent
 *    is `prices[0]` since `prices` is pre-sorted ascending. We implement the
 *    corrected version; see the marked line below.
 *
 * Pure function, deterministic, no I/O. Empty array = no outliers.
 */
import type { OutlierFlag } from '../types.js';

/**
 * Linear-interpolation percentile of a *pre-sorted ascending* array. Matches
 * the brief's helper verbatim (idx = (p/100) * (n-1), bracket between
 * neighbours).
 */
function percentile(sorted: number[], p: number): number {
  const idx = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  // `noUncheckedIndexedAccess`: these accesses are safe because callers only
  // invoke this from inside `detectOutliers` after the n>=2 early-exit, and
  // p in [0, 100] so lo,hi are in [0, n-1]. Fall back to 0 defensively.
  const lov = sorted[lo] ?? 0;
  const hiv = sorted[hi] ?? lov;
  return lov + (hiv - lov) * (idx - lo);
}

export function detectOutliers(
  bids: Array<{ bidder: string; unitPr: number }>,
): OutlierFlag[] {
  const prices = bids.map((b) => b.unitPr).sort((a, b) => a - b);
  const n = prices.length;
  if (n < 2) return [];

  // --- IQR (robust on 4+ bidders, right-skewed distributions) ---
  const iqrFlagged = new Set<string>();
  if (n >= 3) {
    const q1 = percentile(prices, 25);
    const q3 = percentile(prices, 75);
    const iqr = q3 - q1;
    const upper = q3 + 1.5 * iqr;
    const lower = q1 - 1.5 * iqr;
    bids.forEach((b) => {
      if (b.unitPr > upper || b.unitPr < lower) iqrFlagged.add(b.bidder);
    });
  }

  // --- MAD (robust on small samples, 2-3 bidders) ---
  const madFlagged = new Set<string>();
  const median = prices[Math.floor(n / 2)] ?? 0;
  const absDevs = prices
    .map((p) => Math.abs(p - median))
    .sort((a, b) => a - b);
  const mad = absDevs[Math.floor(n / 2)] ?? 0;
  if (mad > 0) {
    bids.forEach((b) => {
      const score = Math.abs(b.unitPr - median) / mad;
      if (score > 2.5) madFlagged.add(b.bidder);
    });
  }

  // --- Ratio to minimum (domain-readable: flags bids > 3x the lowest bid) ---
  const ratioFlagged = new Set<string>();
  // FIX: brief had `const minPrice = prices` (assigns the array); correct is
  // `prices[0]` since `prices` is pre-sorted ascending.
  const minPrice = prices[0] ?? 0;
  if (minPrice > 0) {
    bids.forEach((b) => {
      if (b.unitPr / minPrice > 3) ratioFlagged.add(b.bidder);
    });
  }

  // Merge: a bidder is flagged if caught by any method.
  const allFlagged = new Set<string>([
    ...iqrFlagged,
    ...madFlagged,
    ...ratioFlagged,
  ]);
  const mean = prices.reduce((s, v) => s + v, 0) / n;

  return [...allFlagged].map((bidder) => {
    // `find` returns `BidEntry | undefined` to TS; the bidder came from `bids`
    // so it must exist. Coalesce defensively to keep types honest.
    const bid = bids.find((b) => b.bidder === bidder) ?? {
      bidder,
      unitPr: 0,
    };
    const methods: OutlierFlag['methods'] = [
      ...(iqrFlagged.has(bidder) ? (['iqr'] as const) : []),
      ...(madFlagged.has(bidder) ? (['mad'] as const) : []),
      ...(ratioFlagged.has(bidder) ? (['ratio_to_min'] as const) : []),
    ];
    return {
      bidder,
      unitPr: bid.unitPr,
      deviation: bid.unitPr > mean ? 'high' : 'low',
      methods,
      detail:
        `$${bid.unitPr.toFixed(2)} vs mean $${mean.toFixed(2)}, ` +
        `min $${minPrice.toFixed(2)} ` +
        `(flagged by: ${methods.join(', ')})`,
    };
  });
}
