/**
 * Group parsed CSV rows by (PROJ_ID, ITEM_NO) and render the natural-language
 * summary that gets embedded.
 *
 * Per brief §CSV Ingestion + plan §4 step 3:
 *  - Group key = `PROJ_ID + ITEM_NO`.
 *  - Summary format matches the brief's worked example exactly.
 *  - Outliers are computed per group via `detectOutliers` (Step 4) and stored
 *    in metadata; any non-empty flags are additively appended to the group's
 *    caveats. qualityScore is NOT demerited by outliers — they're
 *    informational, not data-quality issues.
 *  - `qualityScore` for the group = mean of constituent row scores.
 *  - `caveats` for the group = de-duplicated union of row caveats plus any
 *    "Outlier: <bidder> flagged by <methods>" entries.
 *
 * Interaction with headerless ingestion (csv.ts): when PROJ_ID/ITEM_NO are
 * synthesized (PROJ_ID from the filename, ITEM_NO from a hash of ITEM_DESC),
 * distinct ITEM_DESC values produce distinct ITEM_NO values, so this grouping
 * naturally yields one group per distinct item without changes here.
 */

import type { OutlierFlag } from '../types.js';
import type { ParsedCsvRow } from './csv.js';
import { detectOutliers } from './outliers.js';

export interface BidEntry {
  bidder: string;
  unitPr: number;
  extAmt: number;
  bidRank: number;
  bidTotal: number;
  qty: number;
  engEstUnitPr: number;
}

export interface GroupedChunk {
  summary: string;
  metadata: {
    projId: string;
    itemNo: string;
    itemDesc: string;
    unit: string;
    bids: BidEntry[];
    outliers: OutlierFlag[];
    qualityScore: number;
    caveats: string[];
  };
  groupKey: string;
}

/** Format a number as US currency without cents-overflow weirdness. */
function fmtMoney(n: number): string {
  return `$${n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

/**
 * Format a dollar amount for the EXT_AMT range. The brief's example shows
 * whole dollars with thousands separators (e.g. `$140,598–$219,657`); we
 * round to the nearest dollar to stay faithful to that style.
 */
function fmtMoneyShort(n: number): string {
  return `$${Math.round(n).toLocaleString('en-US')}`;
}

/**
 * Render the summary string. Matches the brief's example:
 *   "ITEM 4040350 — ASPHALT SURFACE COURSE TYPE D (TON): 3 bids in project 0676350.
 *    Bidders: Blythe ($93.90), Satterfield ($122.00), Palmetto ($146.70).
 *    Rank 1 bidder: Blythe Construction. EXT_AMT range: $140,598–$219,657."
 */
function renderSummary(
  projId: string,
  itemNo: string,
  itemDesc: string,
  unit: string,
  bids: BidEntry[],
): string {
  const bidderList = bids
    .map((b) => `${b.bidder} (${fmtMoney(b.unitPr)})`)
    .join(', ');

  const rank1 = bids.find((b) => b.bidRank === 1);
  const rank1Name = rank1 ? rank1.bidder : 'unknown';

  const extAmts = bids.map((b) => b.extAmt);
  const minExt = Math.min(...extAmts);
  const maxExt = Math.max(...extAmts);

  return (
    `ITEM ${itemNo} — ${itemDesc} (${unit}): ${bids.length} bids in project ${projId}. ` +
    `Bidders: ${bidderList}. ` +
    `Rank 1 bidder: ${rank1Name}. ` +
    `EXT_AMT range: ${fmtMoneyShort(minExt)}–${fmtMoneyShort(maxExt)}.`
  );
}

function dedupe<T>(xs: T[]): T[] {
  return Array.from(new Set(xs));
}

function mean(xs: number[]): number {
  if (xs.length === 0) return 0;
  return xs.reduce((s, v) => s + v, 0) / xs.length;
}

export function groupCsvRows(parsed: ParsedCsvRow[]): GroupedChunk[] {
  // Bucket by composite key.
  const buckets = new Map<string, ParsedCsvRow[]>();
  for (const pr of parsed) {
    const key = `${pr.row.PROJ_ID}::${pr.row.ITEM_NO}`;
    const bucket = buckets.get(key);
    if (bucket) {
      bucket.push(pr);
    } else {
      buckets.set(key, [pr]);
    }
  }

  const groups: GroupedChunk[] = [];
  for (const [groupKey, rows] of buckets) {
    const first = rows[0];
    // Defensive: a bucket created from a non-empty insert is always non-empty,
    // but `noUncheckedIndexedAccess` still types `first` as possibly undefined.
    if (!first) continue;

    const projId = first.row.PROJ_ID;
    const itemNo = first.row.ITEM_NO;
    const itemDesc = first.row.ITEM_DESC;
    const unit = first.row.UNIT;

    const bids: BidEntry[] = rows.map((r) => ({
      bidder: r.row.BIDDER,
      unitPr: r.row.UNIT_PR,
      extAmt: r.row.EXT_AMT,
      bidRank: r.row.BID_RANK,
      bidTotal: r.row.BID_TOTAL,
      qty: r.row.QTY,
      engEstUnitPr: r.row.ENG_EST_UNIT_PR,
    }));

    const summary = renderSummary(projId, itemNo, itemDesc, unit, bids);

    const qualityScore = mean(rows.map((r) => r.qualityScore));

    // Outliers are detected per group; they are NOT a quality demerit
    // (qualityScore is unchanged) — they're informational signals that the
    // agent surfaces in answers.
    const outliers = detectOutliers(
      bids.map((b) => ({ bidder: b.bidder, unitPr: b.unitPr })),
    );

    // Additively append a per-flag caveat for each detected outlier, on top
    // of the row-level caveats. Never reset existing caveats.
    const rowCaveats = rows.flatMap((r) => r.caveats);
    const outlierCaveats = outliers.map(
      (o) => `Outlier: ${o.bidder} flagged by ${o.methods.join(', ')}`,
    );
    const caveats = dedupe([...rowCaveats, ...outlierCaveats]);

    groups.push({
      summary,
      groupKey,
      metadata: {
        projId,
        itemNo,
        itemDesc,
        unit,
        bids,
        outliers,
        qualityScore,
        caveats,
      },
    });
  }

  return groups;
}
