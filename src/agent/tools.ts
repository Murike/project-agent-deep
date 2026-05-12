/**
 * Agent tools (brief §Agent Tools + plan §4 step 7).
 *
 * Three Vercel AI SDK `tool()` instances, each with a Zod input schema and an
 * `execute` function that returns plain JSON-serializable data. The names,
 * descriptions, and parameter shapes mirror the brief verbatim so the agent
 * loop wired up in Step 8 can use these tools without further translation.
 *
 * ---
 * Naming note: the brief's snippet uses `parameters: z.object(...)`; the
 * Vercel AI SDK at v6 renamed that field to `inputSchema`. We use the modern
 * field name (the brief's snippet predates the rename) — the semantics are
 * identical and this is the only field that took the brief literally would
 * fail at runtime against the installed SDK.
 *
 * ---
 * Why no LLM call in `analyzeBidItems`?
 *
 * Brief §Agent Tools is explicit: the tool runs "pure computation, no LLM"
 * over the already-stored CSV chunks. The agent (Step 8) is the LLM; the
 * tools are deterministic helpers it can lean on for numeric facts. Tests
 * therefore exercise these tools without ever hitting an OpenAI endpoint.
 *
 * ---
 * `methods` display transform (underscore-to-hyphen normalization):
 *
 * Internally `OutlierFlag.methods` uses the snake-case token `ratio_to_min`
 * (matches the brief's TypeScript union exactly). For human-readable output
 * (the brief's example phrasing is "flagged by IQR and ratio-to-min") we add
 * a `methods_display` array on each `outlier_detection` row with the hyphenated
 * form, and keep the raw token in `methods_raw` so tests / downstream code
 * never have to guess which transform was applied.
 */
import { tool } from 'ai';
import { z } from 'zod';
import type { OutlierFlag } from '../types.js';
import { hybridSearch, type HybridResult } from '../store/retrieval.js';
import { getAllChunks, type StoredChunkView } from '../store/chroma.js';

/** Default per-list topK used by `searchDocuments`. Matches brief default. */
const DEFAULT_SEARCH_TOP_K = 5;

/** Default qualityScore floor for `searchDocuments`. Matches brief default. */
const DEFAULT_SEARCH_MIN_QUALITY_SCORE = 0.6;

/** Default `n` for `analyzeBidItems({ operation: 'top_n_by_price' })`. */
const DEFAULT_TOP_N = 5;

/** Confidence floor when `requireHighConfidence: true` in `queryPlanSet`. */
const PLAN_SET_HIGH_CONFIDENCE_FLOOR = 0.85;

/** Confidence floor when `requireHighConfidence: false` in `queryPlanSet`. */
const PLAN_SET_DEFAULT_FLOOR = 0.5;

/** Topic-search topK for `queryPlanSet`. Brief uses 5. */
const PLAN_SET_TOP_K = 5;

// ---------------------------------------------------------------------------
// Bid-metadata helpers — shape-narrowing for the analyzeBidItems operations.
// ---------------------------------------------------------------------------

/**
 * Shape of one row inside a CSV chunk's `metadata.bids` (see
 * `src/ingest/csv-grouping.ts`). Mirrored here so the tool can narrow the
 * Chroma store's `Record<string, unknown>` payload to a typed structure
 * without importing the grouping module's internal types.
 */
interface BidEntryShape {
  bidder: string;
  unitPr: number;
  extAmt: number;
  bidRank: number;
  bidTotal: number;
  qty: number;
  engEstUnitPr: number;
}

/** Shape of one CSV chunk's metadata after Step 3 / Step 4 finish with it. */
interface CsvChunkMetadata {
  projId: string;
  itemNo: string;
  itemDesc: string;
  unit: string;
  bids: BidEntryShape[];
  outliers: OutlierFlag[];
  qualityScore: number;
  caveats: string[];
}

/** Narrow a stored chunk's metadata to `CsvChunkMetadata`. Returns null on shape mismatch. */
function asCsvMetadata(metadata: Record<string, unknown>): CsvChunkMetadata | null {
  if (
    typeof metadata.projId !== 'string' ||
    typeof metadata.itemNo !== 'string' ||
    typeof metadata.itemDesc !== 'string' ||
    typeof metadata.unit !== 'string' ||
    !Array.isArray(metadata.bids) ||
    !Array.isArray(metadata.outliers)
  ) {
    return null;
  }
  return metadata as unknown as CsvChunkMetadata;
}

/**
 * Apply an optional `{ itemNo?, bidder?, projId? }` filter to a CSV chunk
 * + bid pair. `bidder` is matched against the bid; `itemNo` / `projId` against
 * the group metadata.
 *
 * ---
 * Empty-string treatment (Step 8 smoke-test fix):
 *
 * `gpt-4o` (and most current tool-calling models) defensively fill in every
 * optional field of a tool's input schema, often as `""` for optional strings
 * even when the system prompt instructs it to omit the filter entirely. Without
 * a guard, `filter: { itemNo: "", bidder: "", projId: "" }` would exclude every
 * row (no real id equals the empty string). We therefore treat an empty string
 * the same way we treat `undefined`: as "no filter on this field." Any caller
 * that genuinely needs to match against a literal empty string would have to be
 * doing something pathological (no CSV row has an empty itemNo/projId, and no
 * bidder is named `""`), so there's no realistic semantics loss.
 */
function matchesFilter(
  meta: CsvChunkMetadata,
  bid: BidEntryShape | null,
  filter: { itemNo?: string; bidder?: string; projId?: string } | undefined,
): boolean {
  if (!filter) return true;
  if (typeof filter.itemNo === 'string' && filter.itemNo !== '' && filter.itemNo !== meta.itemNo) {
    return false;
  }
  if (typeof filter.projId === 'string' && filter.projId !== '' && filter.projId !== meta.projId) {
    return false;
  }
  if (typeof filter.bidder === 'string' && filter.bidder !== '') {
    if (!bid || filter.bidder !== bid.bidder) return false;
  }
  return true;
}

/**
 * Transform the snake-case `OutlierFlag.methods` token list into the
 * hyphenated form the brief uses in its phrasing ("flagged by IQR and
 * ratio-to-min"). Keeps everything else (`iqr`, `mad`) as-is — they have no
 * underscore — so the rule is `ratio_to_min` → `ratio-to-min`.
 */
function transformMethodsForDisplay(methods: OutlierFlag['methods']): string[] {
  return methods.map((m) => (m === 'ratio_to_min' ? 'ratio-to-min' : m));
}

/** Return all stored CSV chunks paired with their narrowed metadata, skipping malformed ones. */
function loadCsvChunksWithMeta(): Array<{ chunk: StoredChunkView; meta: CsvChunkMetadata }> {
  const out: Array<{ chunk: StoredChunkView; meta: CsvChunkMetadata }> = [];
  for (const chunk of getAllChunks('csv')) {
    const meta = asCsvMetadata(chunk.metadata);
    if (!meta) continue;
    out.push({ chunk, meta });
  }
  return out;
}

// ---------------------------------------------------------------------------
// searchDocuments — hybrid retrieval over csv | pdf | both.
// ---------------------------------------------------------------------------

const searchDocumentsInput = z.object({
  query: z.string(),
  source: z.enum(['csv', 'pdf', 'both']).default('both'),
  topK: z.number().int().min(1).max(20).default(DEFAULT_SEARCH_TOP_K),
  minQualityScore: z.number().min(0).max(1).default(DEFAULT_SEARCH_MIN_QUALITY_SCORE),
});

/** Shape of one row in `searchDocuments.execute`'s response. */
export interface SearchDocumentsRow {
  id: string;
  document: string;
  metadata: Record<string, unknown>;
  score: number;
}

/** Public response shape of `searchDocuments.execute`. */
export interface SearchDocumentsResult {
  chunks: SearchDocumentsRow[];
  count: number;
}

/**
 * Run `hybridSearch` against the requested collection(s). For `source: 'both'`
 * we call `hybridSearch` twice (csv + pdf), concatenate, then sort by score
 * descending and slice to `topK`. Concatenation + global sort preserves RRF's
 * intra-collection rankings while still giving the agent a single ranked list.
 */
async function executeSearchDocuments(
  args: z.infer<typeof searchDocumentsInput>,
): Promise<SearchDocumentsResult> {
  const { query, source, topK, minQualityScore } = args;

  let hits: HybridResult[];
  if (source === 'both') {
    const [csv, pdf] = await Promise.all([
      hybridSearch({ query, collection: 'csv', topK, minQualityScore }),
      hybridSearch({ query, collection: 'pdf', topK, minQualityScore }),
    ]);
    hits = [...csv, ...pdf].sort((a, b) => b.score - a.score).slice(0, topK);
  } else {
    hits = await hybridSearch({ query, collection: source, topK, minQualityScore });
  }

  const chunks: SearchDocumentsRow[] = hits.map((h) => ({
    id: h.id,
    document: h.document,
    metadata: h.metadata,
    score: h.score,
  }));
  return { chunks, count: chunks.length };
}

const searchDocuments = tool({
  description:
    'Search ingested project files with a natural language query. ' +
    "Use source='csv' for bid data, 'pdf' for plan specifications, 'both' for general queries.",
  inputSchema: searchDocumentsInput,
  execute: async (args) => executeSearchDocuments(args),
});

// ---------------------------------------------------------------------------
// analyzeBidItems — pure-computation numeric analysis of stored CSV chunks.
// ---------------------------------------------------------------------------

const analyzeBidItemsInput = z.object({
  operation: z.enum([
    'top_n_by_price',
    'outlier_detection',
    'summarize',
    'compare_bidders',
  ]),
  filter: z
    .object({
      itemNo: z.string().optional(),
      bidder: z.string().optional(),
      projId: z.string().optional(),
    })
    .optional(),
  n: z.number().int().optional(),
});

/** Row returned by `top_n_by_price`. */
export interface TopNByPriceRow {
  projId: string;
  itemNo: string;
  itemDesc: string;
  unit: string;
  bidder: string;
  unitPr: number;
  extAmt: number;
  qty: number;
  /**
   * Engineer's estimated unit price for this item. The sample CSV ships with
   * `ENG_EST_UNIT_PR = 0` for every row — surfaced here so the agent (Step 8)
   * can populate the engineer-estimate-unavailable caveat per brief §Agent
   * Answer Schema rule 3 ("populate data_caveats when data is zero").
   */
  engEstUnitPr: number;
}

/** Row returned by `outlier_detection`. */
export interface OutlierDetectionRow {
  groupKey: string;
  projId: string;
  itemNo: string;
  itemDesc: string;
  bidder: string;
  unitPr: number;
  methods: string[];           // alias of methods_display (hyphenated; the brief's phrasing)
  methods_display: string[];   // ['iqr', 'mad', 'ratio-to-min']
  methods_raw: OutlierFlag['methods']; // raw snake_case tokens
  deviation: 'high' | 'low';
  detail: string;
}

/** Per-unit aggregate inside `summarize`. */
export interface SummaryByUnit {
  unit: string;
  totalQty: number;
  itemCount: number;
  totalExt: number;
}

/** Per-project aggregate inside `summarize`. */
export interface SummaryProjectExt {
  projId: string;
  totalExt: number;
  itemCount: number;
}

/** Full response shape of the `summarize` operation. */
export interface SummarizeResult {
  totalItems: number;
  totalProjects: number;
  byUnit: SummaryByUnit[];
  topProjectsByExtAmt: SummaryProjectExt[];
}

/** Row returned by `compare_bidders`. */
export interface CompareBidderRow {
  bidder: string;
  itemsWon: number;
  totalItemsBidOn: number;
  totalExtBid: number;
}

/**
 * Discriminated-union return shape of `analyzeBidItems`. The agent can match
 * on `operation` to decide which row type it received.
 */
export type AnalyzeBidItemsResult =
  | { operation: 'top_n_by_price'; rows: TopNByPriceRow[]; count: number }
  | { operation: 'outlier_detection'; rows: OutlierDetectionRow[]; count: number }
  | { operation: 'summarize'; result: SummarizeResult }
  | { operation: 'compare_bidders'; rows: CompareBidderRow[]; count: number };

function operationTopNByPrice(
  groups: Array<{ chunk: StoredChunkView; meta: CsvChunkMetadata }>,
  filter: { itemNo?: string; bidder?: string; projId?: string } | undefined,
  n: number,
): TopNByPriceRow[] {
  const rows: TopNByPriceRow[] = [];
  for (const { meta } of groups) {
    for (const bid of meta.bids) {
      if (!matchesFilter(meta, bid, filter)) continue;
      rows.push({
        projId: meta.projId,
        itemNo: meta.itemNo,
        itemDesc: meta.itemDesc,
        unit: meta.unit,
        bidder: bid.bidder,
        unitPr: bid.unitPr,
        extAmt: bid.extAmt,
        qty: bid.qty,
        engEstUnitPr: bid.engEstUnitPr,
      });
    }
  }
  rows.sort((a, b) => b.extAmt - a.extAmt);
  return rows.slice(0, n);
}

function operationOutlierDetection(
  groups: Array<{ chunk: StoredChunkView; meta: CsvChunkMetadata }>,
  filter: { itemNo?: string; bidder?: string; projId?: string } | undefined,
): OutlierDetectionRow[] {
  const rows: OutlierDetectionRow[] = [];
  for (const { chunk, meta } of groups) {
    for (const flag of meta.outliers) {
      const bid = meta.bids.find((b) => b.bidder === flag.bidder) ?? null;
      if (!matchesFilter(meta, bid, filter)) continue;
      const display = transformMethodsForDisplay(flag.methods);
      rows.push({
        groupKey: chunk.id,
        projId: meta.projId,
        itemNo: meta.itemNo,
        itemDesc: meta.itemDesc,
        bidder: flag.bidder,
        unitPr: flag.unitPr,
        methods: display,
        methods_display: display,
        methods_raw: flag.methods,
        deviation: flag.deviation,
        detail: flag.detail,
      });
    }
  }
  return rows;
}

function operationSummarize(
  groups: Array<{ chunk: StoredChunkView; meta: CsvChunkMetadata }>,
  filter: { itemNo?: string; bidder?: string; projId?: string } | undefined,
): SummarizeResult {
  // "totalItems" = unique (PROJ_ID, ITEM_NO) groups after filter.
  // "totalProjects" = unique PROJ_IDs after filter.
  const items = new Set<string>();
  const projects = new Set<string>();
  const byUnit = new Map<string, { totalQty: number; itemCount: number; totalExt: number }>();
  const byProject = new Map<string, { totalExt: number; itemCount: number }>();

  for (const { meta } of groups) {
    // For `summarize` the bidder filter is interpreted per-bid: we keep any
    // bid matching the filter, and ALSO drop the group from the unit/project
    // aggregates if no bid remains. itemNo/projId filters are group-scope.
    // Empty strings are treated as absent — see `matchesFilter` for the
    // rationale (gpt-4o defensively fills optional strings with "").
    if (
      typeof filter?.itemNo === 'string' &&
      filter.itemNo !== '' &&
      filter.itemNo !== meta.itemNo
    ) {
      continue;
    }
    if (
      typeof filter?.projId === 'string' &&
      filter.projId !== '' &&
      filter.projId !== meta.projId
    ) {
      continue;
    }

    const bidderFilter =
      typeof filter?.bidder === 'string' && filter.bidder !== '' ? filter.bidder : null;
    const groupBids = meta.bids.filter((bid) =>
      bidderFilter === null ? true : bidderFilter === bid.bidder,
    );
    if (groupBids.length === 0) continue;

    items.add(`${meta.projId}::${meta.itemNo}`);
    projects.add(meta.projId);

    const repBid = groupBids[0]; // QTY is per-group, not per-bid, so any bid's qty is fine
    const groupExt = groupBids.reduce((s, b) => s + b.extAmt, 0);

    const unitAgg = byUnit.get(meta.unit) ?? { totalQty: 0, itemCount: 0, totalExt: 0 };
    unitAgg.totalQty += repBid ? repBid.qty : 0;
    unitAgg.itemCount += 1;
    unitAgg.totalExt += groupExt;
    byUnit.set(meta.unit, unitAgg);

    const projAgg = byProject.get(meta.projId) ?? { totalExt: 0, itemCount: 0 };
    projAgg.totalExt += groupExt;
    projAgg.itemCount += 1;
    byProject.set(meta.projId, projAgg);
  }

  const byUnitRows: SummaryByUnit[] = [...byUnit.entries()]
    .map(([unit, agg]) => ({ unit, ...agg }))
    .sort((a, b) => b.totalExt - a.totalExt);

  const topProjectsByExtAmt: SummaryProjectExt[] = [...byProject.entries()]
    .map(([projId, agg]) => ({ projId, ...agg }))
    .sort((a, b) => b.totalExt - a.totalExt);

  return {
    totalItems: items.size,
    totalProjects: projects.size,
    byUnit: byUnitRows,
    topProjectsByExtAmt,
  };
}

function operationCompareBidders(
  groups: Array<{ chunk: StoredChunkView; meta: CsvChunkMetadata }>,
  filter: { itemNo?: string; bidder?: string; projId?: string } | undefined,
): CompareBidderRow[] {
  const byBidder = new Map<string, { itemsWon: number; totalItemsBidOn: number; totalExtBid: number }>();
  for (const { meta } of groups) {
    for (const bid of meta.bids) {
      if (!matchesFilter(meta, bid, filter)) continue;
      const agg = byBidder.get(bid.bidder) ?? {
        itemsWon: 0,
        totalItemsBidOn: 0,
        totalExtBid: 0,
      };
      agg.totalItemsBidOn += 1;
      agg.totalExtBid += bid.extAmt;
      if (bid.bidRank === 1) agg.itemsWon += 1;
      byBidder.set(bid.bidder, agg);
    }
  }
  return [...byBidder.entries()]
    .map(([bidder, agg]) => ({ bidder, ...agg }))
    .sort((a, b) => b.totalExtBid - a.totalExtBid);
}

async function executeAnalyzeBidItems(
  args: z.infer<typeof analyzeBidItemsInput>,
): Promise<AnalyzeBidItemsResult> {
  const { operation, filter, n } = args;
  const groups = loadCsvChunksWithMeta();
  const limit = typeof n === 'number' && n > 0 ? n : DEFAULT_TOP_N;

  switch (operation) {
    case 'top_n_by_price': {
      const rows = operationTopNByPrice(groups, filter, limit);
      return { operation, rows, count: rows.length };
    }
    case 'outlier_detection': {
      const rows = operationOutlierDetection(groups, filter);
      return { operation, rows, count: rows.length };
    }
    case 'summarize': {
      const result = operationSummarize(groups, filter);
      return { operation, result };
    }
    case 'compare_bidders': {
      const rows = operationCompareBidders(groups, filter);
      return { operation, rows, count: rows.length };
    }
  }
}

const analyzeBidItems = tool({
  description:
    'Structured numeric analysis of bid line items. ' +
    'Use for price rankings, outlier detection, and summaries. Prefer over searchDocuments for any numeric question.',
  inputSchema: analyzeBidItemsInput,
  execute: async (args) => executeAnalyzeBidItems(args),
});

// ---------------------------------------------------------------------------
// queryPlanSet — PDF-scoped retrieval with a confidence floor.
// ---------------------------------------------------------------------------

const queryPlanSetInput = z.object({
  topic: z.string(),
  requireHighConfidence: z.boolean().default(false),
});

/** Response shape of `queryPlanSet.execute`. `confidenceFloor` mirrors what we passed to the retriever. */
export interface QueryPlanSetResult {
  chunks: SearchDocumentsRow[];
  count: number;
  confidenceFloor: number;
}

async function executeQueryPlanSet(
  args: z.infer<typeof queryPlanSetInput>,
): Promise<QueryPlanSetResult> {
  const { topic, requireHighConfidence } = args;
  const confidenceFloor = requireHighConfidence
    ? PLAN_SET_HIGH_CONFIDENCE_FLOOR
    : PLAN_SET_DEFAULT_FLOOR;
  const hits = await hybridSearch({
    query: topic,
    collection: 'pdf',
    minQualityScore: confidenceFloor,
    topK: PLAN_SET_TOP_K,
  });
  const chunks: SearchDocumentsRow[] = hits.map((h) => ({
    id: h.id,
    document: h.document,
    metadata: h.metadata,
    score: h.score,
  }));
  return { chunks, count: chunks.length, confidenceFloor };
}

const queryPlanSet = tool({
  description:
    'Query extracted text from the construction plan set PDF. ' +
    'Always include the returned confidence level in your answer.',
  inputSchema: queryPlanSetInput,
  execute: async (args) => executeQueryPlanSet(args),
});

// ---------------------------------------------------------------------------
// Public exports.
// ---------------------------------------------------------------------------

/**
 * Direct-callable execute functions exposed for tests and for the `scripts/`
 * smoke programs. The Vercel-SDK `tool()` wrapper hides `execute` behind a
 * runtime schema layer; tests want to invoke the deterministic logic without
 * paying that overhead.
 */
export const toolExecutors = {
  searchDocuments: executeSearchDocuments,
  analyzeBidItems: executeAnalyzeBidItems,
  queryPlanSet: executeQueryPlanSet,
};

export { searchDocuments, analyzeBidItems, queryPlanSet };

/** Bundle suitable for passing to `generateText({ tools })`. */
export const tools = { searchDocuments, analyzeBidItems, queryPlanSet };
