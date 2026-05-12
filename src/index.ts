/**
 * CLI entry point — plan §4 step 9.
 *
 * Parses CLI flags, runs ingestion for whichever files were supplied, then
 * hands off to the interactive REPL.
 *
 * ---
 * Supported flags (all optional):
 *
 *   --csv <path>            Path to a bid-tabulation CSV. When provided,
 *                           `ingestCsv` runs and prints a summary line.
 *
 *   --pdf <path>            Path to a plan-set PDF. When provided, `ingestPdf`
 *                           runs and prints a summary line including per-tier
 *                           page counts.
 *
 *   --max-pdf-pages <N>     Cap on the number of PDF pages extracted. Useful
 *                           for the 63-page sample plan set — caps the number
 *                           of pages parsed end-to-end so the REPL starts
 *                           faster. Default: no cap.
 *
 * Both `--csv` and `--pdf` are optional — the REPL still launches with an
 * empty store, which is useful for inspecting the agent's refusal behaviour
 * ("no evidence in context, confidence: low"). This matches the plan §4 step
 * 9 sub-step 2 contract.
 *
 * ---
 * Startup output (one line per phase):
 *
 *   [ingested CSV: N groups, M chunks]            # only when --csv set
 *   [ingested PDF: N pages, tier counts: {...}]   # only when --pdf set
 *   agent ready
 *   Type a question or 'help' for commands.
 *
 * The "agent ready" line preserves the Step 1 stub semantics so a fresh
 * `npm start` (no flags) still emits the line the bootstrap step asserted.
 *
 * ---
 * Error handling:
 *
 * Argument parsing errors and ingestion failures abort the CLI with exit code
 * 1 and a `! Error: <message>` line. The REPL itself (`startRepl`) catches
 * per-question errors without exiting; only failures BEFORE the REPL bring
 * the process down. This separation matches the plan: ingestion errors are
 * fatal (the agent has no data to answer over), but runtime model/tool
 * errors during Q&A are recoverable.
 */
import { parseArgs } from 'node:util';
import process from 'node:process';
import { initStore } from './store/chroma.js';
import { ingestCsv, ingestPdf } from './ingest/pipeline.js';
import { startRepl } from './cli/repl.js';

/**
 * Parse the CLI arguments using Node's built-in `parseArgs`.
 *
 * Validates that `--max-pdf-pages` is a positive integer when provided.
 * Other flags pass through unvalidated — `ingestCsv` / `ingestPdf` raise
 * informative errors if the paths don't exist or aren't readable.
 */
interface ParsedFlags {
  csv?: string;
  pdf?: string;
  maxPdfPages?: number;
}

function parseFlags(argv: string[]): ParsedFlags {
  const { values } = parseArgs({
    args: argv,
    options: {
      csv: { type: 'string' },
      pdf: { type: 'string' },
      'max-pdf-pages': { type: 'string' },
    },
    // `strict: true` rejects unknown flags. We don't want a typo'd `--csb`
    // to silently fall through to no-ingest.
    strict: true,
    // `allowPositionals: false` — we have no positional args. Any positional
    // is a usage error and `parseArgs` will throw.
    allowPositionals: false,
  });

  const out: ParsedFlags = {};
  if (typeof values.csv === 'string') out.csv = values.csv;
  if (typeof values.pdf === 'string') out.pdf = values.pdf;
  if (typeof values['max-pdf-pages'] === 'string') {
    const n = Number.parseInt(values['max-pdf-pages'], 10);
    if (!Number.isFinite(n) || n <= 0) {
      throw new Error(
        `--max-pdf-pages must be a positive integer (got "${values['max-pdf-pages']}")`,
      );
    }
    out.maxPdfPages = n;
  }
  return out;
}

/**
 * Stringify the per-tier counts compactly for the startup summary line.
 * Example: `{text_layer: 2, ocr: 1}`. Sorted alphabetically for stability.
 */
function formatTierCounts(counts: Record<string, number>): string {
  const entries = Object.entries(counts).sort(([a], [b]) => a.localeCompare(b));
  return `{${entries.map(([k, v]) => `${k}: ${v}`).join(', ')}}`;
}

/**
 * Main CLI entry. Wraps the body in try/catch so we can render a clean error
 * line and exit with code 1 on any startup failure.
 */
async function main(): Promise<void> {
  let flags: ParsedFlags;
  try {
    // process.argv: [node, script, ...args] — slice off the first two.
    flags = parseFlags(process.argv.slice(2));
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    process.stderr.write(`! Error: ${msg}\n`);
    process.exit(1);
  }

  // Initialize the in-memory store FIRST. `ingestCsv` / `ingestPdf` both
  // require it; this also wipes any prior state if the CLI is restarted in
  // a long-running shell.
  initStore();

  // --- CSV ingestion ---
  if (flags.csv) {
    try {
      const result = await ingestCsv(flags.csv);
      process.stdout.write(
        `[ingested CSV: ${result.groups} groups, ${result.chunks.length} chunks]\n`,
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      process.stderr.write(`! Error ingesting CSV (${flags.csv}): ${msg}\n`);
      process.exit(1);
    }
  }

  // --- PDF ingestion ---
  if (flags.pdf) {
    try {
      const opts =
        flags.maxPdfPages !== undefined ? { maxPages: flags.maxPdfPages } : {};
      const result = await ingestPdf(flags.pdf, opts);
      // `chunksInserted` is the number of pages we actually embedded; total
      // pages is the sum of all tier counts (including any skipped_empty).
      const totalPages = Object.values(result.tierCounts).reduce(
        (a, b) => a + b,
        0,
      );
      process.stdout.write(
        `[ingested PDF: ${totalPages} pages, tier counts: ${formatTierCounts(result.tierCounts)}]\n`,
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      process.stderr.write(`! Error ingesting PDF (${flags.pdf}): ${msg}\n`);
      process.exit(1);
    }
  }

  // --- REPL ---
  process.stdout.write('agent ready\n');
  process.stdout.write("Type a question or 'help' for commands.\n");
  await startRepl();
}

// Top-level await would be nicer, but the existing module is set up as a
// classic CommonJS-style entry. `void main()` swallows the returned promise;
// any unhandled rejection still trips Node's default handler and prints a
// stack — that's the loud failure mode we want for unexpected errors.
void main();
