/**
 * Outlier detection tests (brief §Outlier Detection, plan §4 step 4).
 *
 * Coverage:
 *  - Two-bid asymmetric group (one 4x the other): the brief's MAD formula
 *    cannot flag with n=2 (median + MAD math bounds the score at 1.0), so
 *    only `ratio_to_min` fires; IQR is silent because n < 3. We assert the
 *    actual behavior: `ratio_to_min` flags the high bidder, MAD and IQR do
 *    not. (The task description's expectation of MAD + ratio_to_min for the
 *    2-bid case is mathematically impossible under the brief's formula.)
 *  - Five bids with `[1, 1, 1, 1, 100]`: MAD === 0 because >=50% of bids
 *    equal the median, so MAD is skipped per spec; IQR and ratio_to_min fire.
 *  - Five bids with `[10, 11, 12, 13, 100]`: non-zero MAD, so all three
 *    methods fire on the 100 outlier.
 *  - Five uniform bids: empty array.
 *  - Single bid: empty array (n < 2 early-exit).
 *  - Every returned flag has a non-empty `methods` array.
 *  - The `detail` string includes the price, mean, min, and methods list.
 */
import { describe, expect, it } from 'vitest';
import { detectOutliers } from '../src/ingest/outliers.js';

describe('detectOutliers', () => {
  it('flags the high bidder via ratio_to_min with two bids 4x apart (IQR + MAD silent)', () => {
    const flags = detectOutliers([
      { bidder: 'Low Co', unitPr: 100 },
      { bidder: 'High Co', unitPr: 400 },
    ]);

    expect(flags).toHaveLength(1);
    const flag = flags[0]!;
    expect(flag.bidder).toBe('High Co');
    expect(flag.unitPr).toBe(400);
    expect(flag.deviation).toBe('high');
    // n < 3, so IQR is silent. MAD math with n=2 caps the score at 1.0
    // (median of two = upper bid, MAD = deviation of lower), so MAD never
    // crosses the 2.5 threshold — only ratio_to_min can flag.
    expect(flag.methods).toContain('ratio_to_min');
    expect(flag.methods).not.toContain('iqr');
    expect(flag.methods).not.toContain('mad');
  });

  it('flags one obvious outlier in five bids via IQR + ratio_to_min when MAD is zero', () => {
    // [1, 1, 1, 1, 100] — median = 1, absDevs sorted = [0,0,0,0,99],
    // MAD = absDevs[floor(5/2)] = absDevs[2] = 0, so MAD is skipped.
    const flags = detectOutliers([
      { bidder: 'A', unitPr: 1 },
      { bidder: 'B', unitPr: 1 },
      { bidder: 'C', unitPr: 1 },
      { bidder: 'D', unitPr: 1 },
      { bidder: 'Outlier Co', unitPr: 100 },
    ]);

    expect(flags).toHaveLength(1);
    const flag = flags[0]!;
    expect(flag.bidder).toBe('Outlier Co');
    expect(flag.unitPr).toBe(100);
    expect(flag.deviation).toBe('high');
    expect(flag.methods).toContain('iqr');
    expect(flag.methods).toContain('ratio_to_min');
    // MAD is skipped because >=50% of bids equal the median.
    expect(flag.methods).not.toContain('mad');
  });

  it('flags one obvious outlier in five bids via all three methods when MAD is nonzero', () => {
    // [10, 11, 12, 13, 100] — median = 12, absDevs sorted = [0,1,1,2,88],
    // MAD = absDevs[2] = 1. Score for 100 = |100-12|/1 = 88 >> 2.5 → flagged.
    const flags = detectOutliers([
      { bidder: 'A', unitPr: 10 },
      { bidder: 'B', unitPr: 11 },
      { bidder: 'C', unitPr: 12 },
      { bidder: 'D', unitPr: 13 },
      { bidder: 'Outlier Co', unitPr: 100 },
    ]);

    expect(flags).toHaveLength(1);
    const flag = flags[0]!;
    expect(flag.bidder).toBe('Outlier Co');
    expect(flag.unitPr).toBe(100);
    expect(flag.deviation).toBe('high');
    expect(flag.methods).toEqual(
      expect.arrayContaining(['iqr', 'mad', 'ratio_to_min']),
    );
    expect(flag.methods).toHaveLength(3);
  });

  it('returns an empty array for five uniform bids', () => {
    const flags = detectOutliers([
      { bidder: 'A', unitPr: 5 },
      { bidder: 'B', unitPr: 5 },
      { bidder: 'C', unitPr: 5 },
      { bidder: 'D', unitPr: 5 },
      { bidder: 'E', unitPr: 5 },
    ]);
    expect(flags).toEqual([]);
  });

  it('returns an empty array for a single bid (n < 2 early-exit)', () => {
    const flags = detectOutliers([{ bidder: 'Solo', unitPr: 42 }]);
    expect(flags).toEqual([]);
  });

  it('returns an empty array for zero bids (n < 2 early-exit)', () => {
    expect(detectOutliers([])).toEqual([]);
  });

  it('every returned flag has a non-empty methods array', () => {
    // Multiple flagging cases to stress the invariant.
    const cases: Array<Array<{ bidder: string; unitPr: number }>> = [
      [
        { bidder: 'L', unitPr: 50 },
        { bidder: 'H', unitPr: 250 },
      ],
      [
        { bidder: 'A', unitPr: 1 },
        { bidder: 'B', unitPr: 1 },
        { bidder: 'C', unitPr: 1 },
        { bidder: 'D', unitPr: 1 },
        { bidder: 'E', unitPr: 100 },
      ],
      [
        { bidder: 'A', unitPr: 10 },
        { bidder: 'B', unitPr: 11 },
        { bidder: 'C', unitPr: 12 },
        { bidder: 'D', unitPr: 13 },
        { bidder: 'E', unitPr: 100 },
      ],
    ];
    for (const bids of cases) {
      const flags = detectOutliers(bids);
      expect(flags.length).toBeGreaterThan(0);
      for (const f of flags) {
        expect(f.methods.length).toBeGreaterThan(0);
      }
    }
  });

  it('detail string includes the actual price, mean, min, and methods list', () => {
    // Use the all-three-methods case so the detail names every detector.
    const flags = detectOutliers([
      { bidder: 'A', unitPr: 10 },
      { bidder: 'B', unitPr: 11 },
      { bidder: 'C', unitPr: 12 },
      { bidder: 'D', unitPr: 13 },
      { bidder: 'Outlier Co', unitPr: 100 },
    ]);

    expect(flags).toHaveLength(1);
    const flag = flags[0]!;
    // Mean of [10, 11, 12, 13, 100] = 146/5 = 29.20; min = 10.
    expect(flag.detail).toContain('$100.00');
    expect(flag.detail).toContain('$29.20');
    expect(flag.detail).toContain('$10.00');
    // Methods list should be present in the detail.
    expect(flag.detail).toContain('iqr');
    expect(flag.detail).toContain('mad');
    expect(flag.detail).toContain('ratio_to_min');
    expect(flag.detail).toContain('flagged by');
  });
});
