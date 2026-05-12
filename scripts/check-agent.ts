/**
 * Step 8 checkpoint script — end-to-end agent loop smoke test.
 *
 * Invoke with: `npx tsx scripts/check-agent.ts`
 *
 * Requires `OPENAI_API_KEY` in `process.env` (real model call + real
 * embedder). If the key is missing the script exits with a clear note; unit
 * tests do not depend on this script.
 *
 * What it does (plan §4 step 8 sub-step 4):
 *   1. initStore()
 *   2. ingestCsv(sample_bid_tabulation.csv)
 *   3. (optionally) ingestPdf(plans.pdf, { maxPages: 3 }) — skipped by default
 *      because OCR is slow; set INGEST_PDF=1 to enable.
 *   4. askAgent('What are the top 5 most expensive bid items?')
 *   5. Print: tool-call trace, parsed AgentAnswer (pretty JSON), and the
 *      `AgentAnswerSchema.safeParse` success bool (which should be true
 *      because askAgent always returns a schema-valid object).
 */
import { initStore, getAllChunks } from '../src/store/chroma.js';
import { ingestCsv, ingestPdf } from '../src/ingest/pipeline.js';
import { askAgent } from '../src/agent/agent.js';
import { AgentAnswerSchema } from '../src/types.js';
import { toolExecutors } from '../src/agent/tools.js';

const SAMPLE_CSV =
  '/home/richter/Downloads/take home/Edgevanta/project-1-bid-data/sample_bid_tabulation.csv';
const SAMPLE_PDF =
  '/home/richter/Downloads/take home/Edgevanta/project-1-bid-data/plans.pdf';

async function main(): Promise<void> {
  if (!process.env.OPENAI_API_KEY) {
    console.log(
      'OPENAI_API_KEY not set — skipping agent smoke test. ' +
        'Step 8 unit tests still run via the mocked generateText path.',
    );
    return;
  }

  console.log('Initialising store and ingesting CSV...');
  initStore();
  const ingest = await ingestCsv(SAMPLE_CSV);
  console.log(`  rows=${ingest.rows}  groups=${ingest.groups}  csv-chunks=${getAllChunks('csv').length}`);

  // Sanity-check the tool's direct path so the smoke output makes it clear
  // the tool DOES see the ingested data — if the agent reports "no items",
  // the divergence is in the model's tool-call args, not in the store.
  const direct = await toolExecutors.analyzeBidItems({ operation: 'top_n_by_price', n: 3 });
  if (direct.operation === 'top_n_by_price') {
    console.log(`  direct analyzeBidItems(top_n_by_price, n=3): count=${direct.count}`);
  }

  if (process.env.INGEST_PDF === '1') {
    console.log('\nIngesting PDF (first 3 pages, OCR will take a moment)...');
    const pdf = await ingestPdf(SAMPLE_PDF, { maxPages: 3 });
    console.log(
      `  pdfChunks=${pdf.chunksInserted}  tierCounts=${JSON.stringify(pdf.tierCounts)}`,
    );
  } else {
    console.log('\nSkipping PDF ingest (set INGEST_PDF=1 to enable).');
  }

  const query = 'What are the top 5 most expensive bid items?';
  console.log(`\nAsking agent: ${JSON.stringify(query)}`);
  console.log('(tool calls will be printed below in invocation order)\n');

  const t0 = Date.now();
  const result = await askAgent(query, {
    onToolCall: ({ toolName, input }) => {
      console.log(`  -> ${toolName}(${JSON.stringify(input)})`);
    },
  });
  const elapsedMs = Date.now() - t0;

  console.log(`Tool-call trace (n=${result.toolCalls.length}):`);
  for (const [i, name] of result.toolCalls.entries()) {
    console.log(`  ${i + 1}. ${name}`);
  }
  if (result.toolCalls.length === 0) {
    console.log('  (no tools invoked)');
  }

  console.log('\nParsed AgentAnswer:');
  console.log(JSON.stringify(result.answer, null, 2));

  const parse = AgentAnswerSchema.safeParse(result.answer);
  console.log(`\nAgentAnswerSchema.safeParse(answer).success = ${parse.success}`);

  console.log(`\nElapsed: ${(elapsedMs / 1000).toFixed(2)}s`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
