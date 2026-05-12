/**
 * Ingestion pipeline — orchestrate parse → group → embed → upsert.
 *
 * (Plan §3 file layout; §4 step 6 sub-step 5; §5.)
 *
 * Covers both ingestion legs:
 *  - `ingestCsv(filePath)` → parse → group rows → embed group summaries →
 *    upsert into the `csv` collection.
 *  - `ingestPdf(filePath)` → extract pages (text-layer + OCR fallback) →
 *    embed page text → upsert into the `pdf` collection. One chunk per page,
 *    id `${basename}#p${pageNum}` (1-based pageNum). Pages with empty text
 *    are skipped at the embed step (OpenAI rejects empty strings) but
 *    everything else — including low-confidence OCR — is kept.
 *
 * Both functions assume `initStore()` has been called by the caller (CLI
 * entrypoint or a test). Calling `initStore()` here would wipe any previously
 * ingested collection — we don't want that for a multi-file ingest path.
 *
 * ---
 * Metadata serialization:
 *
 * The in-memory store (`src/store/chroma.ts`) accepts metadata as-is. A
 * real Chroma server would reject nested arrays of objects (`bids: BidEntry[]`
 * is the offender), so when this is swapped to a server we'll stringify
 * `bids` / `outliers` to JSON. That work is deferred until the swap;
 * documenting it here per plan §4 step 6 sub-step 5.
 *
 * ---
 * `summary` IS the embedded text. Each group's natural-language summary
 * (built in Step 3 / `csv-grouping.ts`) is the document fed to the embedder.
 * `id` is the canonical groupKey (`${PROJ_ID}::${ITEM_NO}`); BM25 and the
 * vector store use it as the join key.
 *
 * For PDFs, the embeddable document IS the per-page extracted text and the
 * id is `${basename(filePath)}#p${pageNum}`. The same id format is what the
 * agent reports back as a `sources[].reference` value (brief §Agent Answer
 * Schema), so the grouping must stay stable across runs.
 */
import path from 'node:path';
import { embedMany } from '../embeddings.js';
import { parseCsv } from './csv.js';
import { groupCsvRows, type GroupedChunk } from './csv-grouping.js';
import { extractPdfPages, type ExtractPdfPagesOptions } from './pdf.js';
import { upsertChunks } from '../store/chroma.js';

/** Result returned by `ingestCsv` — useful for downstream BM25 index construction. */
export interface IngestCsvResult {
  /** Number of parsed rows (after salvage; no row is ever dropped). */
  rows: number;
  /** Number of (PROJ_ID, ITEM_NO) groups successfully embedded and stored. */
  groups: number;
  /** The grouped chunks (with metadata), in insertion order. */
  chunks: GroupedChunk[];
}

/**
 * Parse a CSV, group rows, embed each group's summary, upsert into the
 * `csv` collection.
 *
 * `embedderOverride` lets the caller substitute a mock embedder (used by
 * scripts and tests to avoid hitting OpenAI). When omitted, the real
 * batched OpenAI call from `embeddings.ts` is used.
 */
export async function ingestCsv(
  filePath: string,
  embedderOverride?: (texts: string[]) => Promise<Float32Array[]>,
): Promise<IngestCsvResult> {
  const parsed = await parseCsv(filePath);
  const groups = groupCsvRows(parsed);

  if (groups.length === 0) {
    return { rows: parsed.length, groups: 0, chunks: [] };
  }

  const summaries = groups.map((g) => g.summary);
  const embedFn = embedderOverride ?? embedMany;
  const embeddings = await embedFn(summaries);

  if (embeddings.length !== groups.length) {
    throw new Error(
      `ingestCsv: embedder returned ${embeddings.length} vectors for ${groups.length} summaries`,
    );
  }

  const chunks = groups.map((g, i) => {
    const embedding = embeddings[i];
    if (!embedding) {
      // Defensive — TS narrowing under noUncheckedIndexedAccess.
      throw new Error(`ingestCsv: missing embedding for group ${g.groupKey}`);
    }
    return {
      id: g.groupKey,
      document: g.summary,
      embedding,
      metadata: {
        projId: g.metadata.projId,
        itemNo: g.metadata.itemNo,
        itemDesc: g.metadata.itemDesc,
        unit: g.metadata.unit,
        // Nested objects survive in-memory; would need JSON-stringification
        // before a real Chroma server. See module header.
        bids: g.metadata.bids,
        outliers: g.metadata.outliers,
        qualityScore: g.metadata.qualityScore,
        caveats: g.metadata.caveats,
      },
    };
  });

  upsertChunks('csv', chunks);

  return { rows: parsed.length, groups: groups.length, chunks: groups };
}

/**
 * Threshold below which an OCR (or thin text-layer) page is tagged
 * `low_confidence: true` in metadata. Mirrors the brief's 0.6 floor — see
 * plan §8.4. Keeping the constant local to `ingestPdf` so the PDF extractor
 * itself stays a pure text-extraction concern.
 */
const PDF_LOW_CONFIDENCE_THRESHOLD = 0.6;

/** Result returned by `ingestPdf`. */
export interface IngestPdfResult {
  /** Number of page chunks successfully embedded and stored. */
  chunksInserted: number;
  /**
   * Counts of pages per extraction tier — keys are `'text_layer'` / `'ocr'`,
   * plus `'skipped_empty'` for pages whose extracted text was empty (those
   * cannot be embedded by the OpenAI API and are excluded; they still count
   * against the source PDF for diagnostic purposes).
   */
  tierCounts: Record<string, number>;
}

/** Options forwarded to `extractPdfPages`. `maxPages` is the only commonly-tuned one. */
export interface IngestPdfOptions extends ExtractPdfPagesOptions {
  /**
   * Optional embedder override (parity with `ingestCsv`). Tests pass a
   * deterministic fake so the embedding step never hits OpenAI. When omitted,
   * the real `embedMany` is used.
   */
  embedderOverride?: (texts: string[]) => Promise<Float32Array[]>;
}

/**
 * Ingest a PDF into the `pdf` collection.
 *
 * One chunk per page; the page's extracted text IS the embedded document.
 * Page metadata (per brief §PDF Ingestion):
 *
 *   {
 *     source_file: <basename>,
 *     page_num: <1-based>,
 *     method: 'text_layer' | 'ocr',
 *     qualityScore: <0..1>,           // text-layer pages → 1.0; OCR → confidence
 *     warnings: string[],              // 'Low OCR confidence ...' when applicable
 *     low_confidence: boolean,        // qualityScore < 0.6 per brief
 *   }
 *
 * Empty-text pages are skipped at the embed step (the OpenAI API rejects
 * empty inputs); they are counted in `tierCounts.skipped_empty` for
 * visibility but do NOT raise. The brief's contract is "do not discard
 * low-quality pages"; an empty-text page carries no information to embed,
 * so it is the one legitimate skip path.
 */
export async function ingestPdf(
  filePath: string,
  opts: IngestPdfOptions = {},
): Promise<IngestPdfResult> {
  const { embedderOverride, ...extractOpts } = opts;

  const pages = await extractPdfPages(filePath, extractOpts);
  const basename = path.basename(filePath);

  const tierCounts: Record<string, number> = {};
  for (const p of pages) {
    tierCounts[p.method] = (tierCounts[p.method] ?? 0) + 1;
  }

  // Filter out pages with empty/whitespace-only text BEFORE embedding —
  // OpenAI's API rejects empty strings, and the in-memory embedder validates
  // the same way. Record the skip count so the caller can see the gap.
  const embeddable: Array<{ pageNum: number; page: (typeof pages)[number] }> = [];
  pages.forEach((page, idx) => {
    const pageNum = idx + 1;
    if (typeof page.text !== 'string' || page.text.trim() === '') {
      tierCounts.skipped_empty = (tierCounts.skipped_empty ?? 0) + 1;
      return;
    }
    embeddable.push({ pageNum, page });
  });

  if (embeddable.length === 0) {
    return { chunksInserted: 0, tierCounts };
  }

  const embedFn = embedderOverride ?? embedMany;
  const texts = embeddable.map((e) => e.page.text);
  const embeddings = await embedFn(texts);

  if (embeddings.length !== embeddable.length) {
    throw new Error(
      `ingestPdf: embedder returned ${embeddings.length} vectors for ${embeddable.length} pages`,
    );
  }

  const chunks = embeddable.map((e, i) => {
    const embedding = embeddings[i];
    if (!embedding) {
      // Defensive — TS narrowing under noUncheckedIndexedAccess.
      throw new Error(`ingestPdf: missing embedding for page ${e.pageNum}`);
    }
    return {
      id: `${basename}#p${e.pageNum}`,
      document: e.page.text,
      embedding,
      metadata: {
        source_file: basename,
        page_num: e.pageNum,
        method: e.page.method,
        qualityScore: e.page.qualityScore,
        warnings: e.page.warnings,
        low_confidence: e.page.qualityScore < PDF_LOW_CONFIDENCE_THRESHOLD,
      },
    };
  });

  upsertChunks('pdf', chunks);

  return { chunksInserted: chunks.length, tierCounts };
}
