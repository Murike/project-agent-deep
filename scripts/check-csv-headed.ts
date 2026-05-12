/**
 * Headed-CSV happy-path smoke test — confirms the original header-driven
 * code path still works after the headerless-fallback additions.
 *
 * Writes a synthetic CSV with the brief's 13 columns, parses it via
 * `parseCsv`, and prints the resulting summary so we can eyeball that no
 * `Column layout inferred` caveat is emitted.
 */
import { writeFile, unlink } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';

import { parseCsv } from '../src/ingest/csv.js';
import { groupCsvRows } from '../src/ingest/csv-grouping.js';

const HEADED_CSV =
  'PROJ_ID,LET_DT,CNTY,ITEM_NO,ITEM_DESC,UNIT,QTY,ENG_EST_UNIT_PR,UNIT_PR,EXT_AMT,BIDDER,BID_RANK,BID_TOTAL\n' +
  '0676350,2024-05-01,WAKE,4040350,"ASPHALT SURFACE COURSE TYPE D",TON,1497,$100.00,$93.90,"$140,598.30","Blythe Construction",1,"$1,800,000.00"\n' +
  '0676350,2024-05-01,WAKE,4040350,"ASPHALT SURFACE COURSE TYPE D",TON,1497,$100.00,$122.00,"$182,634.00","Satterfield",2,"$1,900,000.00"\n' +
  '0676350,2024-05-01,WAKE,4040350,"ASPHALT SURFACE COURSE TYPE D",TON,1497,$100.00,$146.70,"$219,567.90","Palmetto",3,"$2,000,000.00"\n';

async function main(): Promise<void> {
  const tmp = path.join(tmpdir(), `check-csv-headed-${process.pid}.csv`);
  await writeFile(tmp, HEADED_CSV, 'utf8');
  try {
    const rows = await parseCsv(tmp);
    const groups = groupCsvRows(rows);
    console.log({
      rows: rows.length,
      groups: groups.length,
      firstSummary: groups[0]?.summary,
      firstRowProjId: rows[0]?.row.PROJ_ID,
      firstRowItemNo: rows[0]?.row.ITEM_NO,
      firstRowCaveats: rows[0]?.caveats,
      firstRowQuality: rows[0]?.qualityScore,
    });
  } finally {
    await unlink(tmp).catch(() => {});
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
