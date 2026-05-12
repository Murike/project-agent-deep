/**
 * Step 3 checkpoint script — runs CSV ingestion against the sample bid
 * tabulation and prints a quick summary.
 *
 * Invoke with: `npx tsx scripts/check-csv.ts`
 *
 * Expected output on the (headerless) sample:
 *  - rows = 6
 *  - groups = number of distinct ITEM_DESC values (6 — all 6 sample items
 *    have distinct descriptions)
 *  - firstSummary contains a real ITEM_DESC + bidder + non-zero EXT_AMT range
 *  - sampleCaveats includes "Column layout inferred — verify mapping",
 *    "PROJ_ID synthesized from filename",
 *    "ITEM_NO synthesized from ITEM_DESC",
 *    "Engineer estimate unavailable"
 *
 * The headed-CSV path (a file whose first line includes brief column names)
 * is still exercised by the `parseRow` path through `parseCsv`; this
 * checkpoint only smoke-tests the headerless sample.
 */

import { parseCsv } from '../src/ingest/csv.js';
import { groupCsvRows } from '../src/ingest/csv-grouping.js';

const SAMPLE_CSV =
  '/home/richter/Downloads/take home/Edgevanta/project-1-bid-data/sample_bid_tabulation.csv';

async function main(): Promise<void> {
  const rows = await parseCsv(SAMPLE_CSV);
  const groups = groupCsvRows(rows);

  const firstGroup = groups[0];
  const firstRow = rows[0];

  // Distinct ITEM_DESC count — sanity check for the grouping fallback.
  const distinctItemDescs = new Set(rows.map((r) => r.row.ITEM_DESC)).size;

  console.log({
    rows: rows.length,
    groups: groups.length,
    distinctItemDescs,
    firstSummary: firstGroup?.summary,
    firstGroupItemDesc: firstGroup?.metadata.itemDesc,
    firstGroupBidder: firstGroup?.metadata.bids[0]?.bidder,
    firstGroupExtAmt: firstGroup?.metadata.bids[0]?.extAmt,
    anyCaveats: rows.filter((r) => r.caveats.length > 0).length,
  });

  if (firstRow) {
    console.log('\nFirst row PROJ_ID :', firstRow.row.PROJ_ID);
    console.log('First row ITEM_NO :', firstRow.row.ITEM_NO);
    console.log('First row ITEM_DESC:', firstRow.row.ITEM_DESC);
    console.log('First row UNIT    :', firstRow.row.UNIT);
    console.log('First row BIDDER  :', firstRow.row.BIDDER);
    console.log('First row UNIT_PR :', firstRow.row.UNIT_PR);
    console.log('First row EXT_AMT :', firstRow.row.EXT_AMT);
    console.log('First row caveats :', firstRow.caveats);
    console.log('First row quality :', firstRow.qualityScore);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
