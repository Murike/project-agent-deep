/**
 * Step 6 / Step 7 checkpoint script — runs end-to-end CSV ingestion + hybrid
 * retrieval against the sample bid tabulation, then exercises each of the
 * three agent tools (Step 7) once on the same data so the reviewer can
 * confirm the wiring outside the unit suite.
 *
 * Invoke with: `npx tsx scripts/check-retrieval.ts`
 *
 * Requires `OPENAI_API_KEY` in `process.env` (the embedder is real here,
 * not mocked). If the key is missing the script exits with a clear note —
 * test runs do NOT depend on this script.
 *
 * Expected output:
 *   1. A hybrid search for "pavement marking" returns chunks whose summaries
 *      mention pavement-marking items.
 *   2. `searchDocuments({ query: 'asphalt', source: 'csv', ... })` returns
 *      asphalt-related chunks (smoke test of the tool-level wrapper).
 *   3. `analyzeBidItems({ operation: 'outlier_detection' })` prints any
 *      pre-computed flags from the sample data, with the hyphenated
 *      `methods_display` field demonstrating the `ratio_to_min` →
 *      `ratio-to-min` transform.
 *   4. `analyzeBidItems({ operation: 'top_n_by_price', n: 3 })` prints the
 *      top three bids by EXT_AMT.
 */
import { initStore } from '../src/store/chroma.js';
import { ingestCsv } from '../src/ingest/pipeline.js';
import { hybridSearch } from '../src/store/retrieval.js';
import { toolExecutors } from '../src/agent/tools.js';

const SAMPLE_CSV =
  '/home/richter/Downloads/take home/Edgevanta/project-1-bid-data/sample_bid_tabulation.csv';

async function main(): Promise<void> {
  if (!process.env.OPENAI_API_KEY) {
    console.log(
      'OPENAI_API_KEY not set — skipping retrieval smoke test. ' +
        'The unit tests cover the same code paths with mocked embeddings.',
    );
    return;
  }

  console.log('Initialising store and ingesting CSV...');
  initStore();
  const result = await ingestCsv(SAMPLE_CSV);
  console.log(`  rows=${result.rows}  groups=${result.groups}`);

  // A query the sample data should plausibly answer.
  const query = 'pavement marking';
  console.log(`\nHybrid search for: "${query}"`);
  const hits = await hybridSearch({
    query,
    collection: 'csv',
    topK: 5,
    // Default 0.6 floor — the sample's qualityScore drops to ~0.7 for rows
    // with the synthesized-layout caveats, so 0.6 is the right tolerance.
    minQualityScore: 0.6,
  });

  for (const [i, h] of hits.entries()) {
    const meta = h.metadata as {
      itemDesc?: string;
      itemNo?: string;
      qualityScore?: number;
    };
    console.log(
      `  ${i + 1}. score=${h.score.toFixed(5)}  qS=${(meta.qualityScore ?? 0).toFixed(2)}  ${meta.itemNo ?? '?'}  ${meta.itemDesc ?? '?'}`,
    );
  }
  console.log();

  // --- Step 7: tool-level smoke tests ---
  console.log('searchDocuments({ query: "asphalt", source: "csv" })');
  const sd = await toolExecutors.searchDocuments({
    query: 'asphalt',
    source: 'csv',
    topK: 3,
    minQualityScore: 0.6,
  });
  console.log(`  count=${sd.count}`);
  for (const [i, c] of sd.chunks.entries()) {
    const meta = c.metadata as { itemNo?: string; itemDesc?: string };
    console.log(`  ${i + 1}. score=${c.score.toFixed(5)}  ${meta.itemNo ?? '?'}  ${meta.itemDesc ?? '?'}`);
  }
  console.log();

  console.log('analyzeBidItems({ operation: "outlier_detection" })');
  const od = await toolExecutors.analyzeBidItems({ operation: 'outlier_detection' });
  if (od.operation === 'outlier_detection') {
    console.log(`  flags=${od.count}`);
    for (const row of od.rows.slice(0, 5)) {
      console.log(
        `   - ${row.bidder} @ $${row.unitPr.toFixed(2)} on ${row.itemNo}: ` +
          `methods_display=[${row.methods_display.join(', ')}]  ` +
          `methods_raw=[${row.methods_raw.join(', ')}]`,
      );
    }
  }
  console.log();

  console.log('analyzeBidItems({ operation: "top_n_by_price", n: 3 })');
  const tn = await toolExecutors.analyzeBidItems({ operation: 'top_n_by_price', n: 3 });
  if (tn.operation === 'top_n_by_price') {
    for (const [i, row] of tn.rows.entries()) {
      console.log(
        `  ${i + 1}. ${row.bidder} @ $${row.unitPr.toFixed(2)} on ${row.itemNo} ` +
          `(ext=$${row.extAmt.toFixed(2)})`,
      );
    }
  }
  console.log();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
