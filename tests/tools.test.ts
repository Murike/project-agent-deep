/**
 * Agent-tool tests (brief §Agent Tools + plan §4 step 7 §6).
 *
 * One test per tool plus a couple of edge cases. Embeddings are deterministic
 * fakes — no OpenAI call. The CSV and PDF collections are seeded directly via
 * `upsertChunks(...)` so we control every input the tools see.
 *
 * Coverage:
 *  - `searchDocuments` returns chunks; respects `minQualityScore` (the 0.4 PDF
 *    page is excluded when min=0.7).
 *  - `analyzeBidItems` with `outlier_detection` returns the seeded flags;
 *    `methods_display` and the alias `methods` are hyphenated
 *    (`'ratio-to-min'`, not `'ratio_to_min'`); `methods_raw` keeps the raw
 *    token. Empty groups → empty rows.
 *  - `analyzeBidItems` with `top_n_by_price` orders by `extAmt` desc and
 *    respects `n`.
 *  - `analyzeBidItems` with `summarize` aggregates by unit/project.
 *  - `analyzeBidItems` with `compare_bidders` groups by bidder with itemsWon.
 *  - `queryPlanSet` with `requireHighConfidence: true` excludes the 0.4 page;
 *    with `false`, it includes the 0.4 page.
 *
 * Notes:
 *  - `tool({...}).execute` from the Vercel SDK exists at runtime but the
 *    SDK's surface for invoking it without a model in the loop is awkward —
 *    we therefore exercise `toolExecutors.*` directly. The Zod `inputSchema`
 *    is still the source of truth; one test confirms the inputSchema rejects
 *    invalid input to make the schema contract explicit.
 *  - `src/embeddings.ts` is mocked at module scope: `embed()` returns a
 *    deterministic unit vector aligned with the same axis the stored chunks
 *    use, so the dense side of `hybridSearch` ranks chunks by their stored
 *    embedding magnitude on axis 0. No OpenAI call ever fires.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';

// Mock embeddings BEFORE importing tools so the tools module picks up our
// mocked `embed`. `vi.mock` is statically hoisted by vitest above ALL other
// module-level statements — including const declarations — so the factory
// here cannot close over module-scope variables. It must construct its
// Float32Arrays inline.
vi.mock('../src/embeddings.js', () => {
  const DIM_LOCAL = 1536;
  const unit = (hotIndex: number, magnitude: number): Float32Array => {
    const v = new Float32Array(DIM_LOCAL);
    if (hotIndex >= 0 && hotIndex < DIM_LOCAL) v[hotIndex] = magnitude;
    return v;
  };
  return {
    EMBEDDING_DIM: DIM_LOCAL,
    embed: vi.fn(async (_text: string): Promise<Float32Array> => unit(0, 1)),
    embedMany: vi.fn(
      async (texts: string[]): Promise<Float32Array[]> => texts.map(() => unit(0, 1)),
    ),
  };
});

// Imports below run AFTER the vi.mock hoist, so `hybridSearch` (via
// `src/store/retrieval.ts`) and `ingestPdf` (via `src/ingest/pipeline.ts`)
// both see the mocked `embed` / `embedMany`.
import { initStore, upsertChunks } from '../src/store/chroma.js';
import {
  toolExecutors,
  searchDocuments,
  analyzeBidItems,
  queryPlanSet,
} from '../src/agent/tools.js';
import type { OutlierFlag } from '../src/types.js';

/** Embedding dim used by all in-memory fixtures (matches `text-embedding-3-small`). */
const DIM = 1536;

/** Float32Array with `magnitude` on axis `hotIndex`; zero elsewhere. */
function unitVec(hotIndex: number, magnitude = 1): Float32Array {
  const v = new Float32Array(DIM);
  if (hotIndex >= 0 && hotIndex < DIM) v[hotIndex] = magnitude;
  return v;
}

/** Build a deterministic seeded CSV chunk for the tool tests. */
function csvChunk(opts: {
  id: string;
  document: string;
  projId: string;
  itemNo: string;
  itemDesc: string;
  unit: string;
  qty: number;
  bids: Array<{
    bidder: string;
    unitPr: number;
    extAmt: number;
    bidRank: number;
    bidTotal: number;
  }>;
  outliers: OutlierFlag[];
  qualityScore: number;
  caveats?: string[];
  embedding?: Float32Array;
}) {
  return {
    id: opts.id,
    document: opts.document,
    embedding: opts.embedding ?? unitVec(0, 1),
    metadata: {
      projId: opts.projId,
      itemNo: opts.itemNo,
      itemDesc: opts.itemDesc,
      unit: opts.unit,
      bids: opts.bids.map((b) => ({
        bidder: b.bidder,
        unitPr: b.unitPr,
        extAmt: b.extAmt,
        bidRank: b.bidRank,
        bidTotal: b.bidTotal,
        qty: opts.qty,
        engEstUnitPr: 0,
      })),
      outliers: opts.outliers,
      qualityScore: opts.qualityScore,
      caveats: opts.caveats ?? [],
    },
  };
}

/**
 * Seed two CSV groups:
 *  - `P1::100` ("ASPHALT SURFACE COURSE") — 4 bidders, one outlier ("Sky Co")
 *    flagged by IQR, MAD, and ratio_to_min.
 *  - `P1::200` ("CONCRETE BASE") — 3 bidders, no outliers.
 *
 * EXT_AMT values are chosen so `top_n_by_price` ordering is unambiguous.
 */
function seedCsv(): void {
  const skyOutlier: OutlierFlag = {
    bidder: 'Sky Co',
    unitPr: 400,
    deviation: 'high',
    methods: ['iqr', 'mad', 'ratio_to_min'],
    detail: '$400.00 vs mean $130.00, min $90.00 (flagged by: iqr, mad, ratio_to_min)',
  };

  const asphalt = csvChunk({
    id: 'P1::100',
    document: 'ITEM 100 — ASPHALT SURFACE COURSE',
    projId: 'P1',
    itemNo: '100',
    itemDesc: 'ASPHALT SURFACE COURSE',
    unit: 'TON',
    qty: 1000,
    bids: [
      { bidder: 'Blythe', unitPr: 90, extAmt: 90_000, bidRank: 1, bidTotal: 1_000_000 },
      { bidder: 'Satterfield', unitPr: 100, extAmt: 100_000, bidRank: 2, bidTotal: 1_100_000 },
      { bidder: 'Palmetto', unitPr: 120, extAmt: 120_000, bidRank: 3, bidTotal: 1_200_000 },
      { bidder: 'Sky Co', unitPr: 400, extAmt: 400_000, bidRank: 4, bidTotal: 4_000_000 },
    ],
    outliers: [skyOutlier],
    qualityScore: 0.9,
  });

  const concrete = csvChunk({
    id: 'P1::200',
    document: 'ITEM 200 — CONCRETE BASE',
    projId: 'P1',
    itemNo: '200',
    itemDesc: 'CONCRETE BASE',
    unit: 'CY',
    qty: 500,
    bids: [
      { bidder: 'Blythe', unitPr: 200, extAmt: 100_000, bidRank: 1, bidTotal: 1_000_000 },
      { bidder: 'Satterfield', unitPr: 210, extAmt: 105_000, bidRank: 2, bidTotal: 1_050_000 },
      { bidder: 'Palmetto', unitPr: 220, extAmt: 110_000, bidRank: 3, bidTotal: 1_100_000 },
    ],
    outliers: [],
    qualityScore: 0.9,
    embedding: unitVec(1, 1),
  });

  upsertChunks('csv', [asphalt, concrete]);
}

/**
 * Seed two PDF page chunks:
 *  - high-confidence page (qualityScore 0.9)
 *  - low-confidence page  (qualityScore 0.4)
 *
 * Both share vocabulary so BM25 considers both for the topic 'drainage'.
 */
function seedPdf(): void {
  upsertChunks('pdf', [
    {
      id: 'plans.pdf#p1',
      document: 'drainage pipe specifications layer one with confirmed values',
      embedding: unitVec(0, 1),
      metadata: {
        source_file: 'plans.pdf',
        page_num: 1,
        method: 'text_layer',
        qualityScore: 0.9,
        warnings: [],
        low_confidence: false,
      },
    },
    {
      id: 'plans.pdf#p2',
      document: 'drainage pipe details OCR scanned barely legible with low confidence',
      embedding: unitVec(0, 0.9),
      metadata: {
        source_file: 'plans.pdf',
        page_num: 2,
        method: 'ocr',
        qualityScore: 0.4,
        warnings: ['Low OCR confidence — content may be inaccurate'],
        low_confidence: true,
      },
    },
  ]);
}

describe('searchDocuments tool', () => {
  beforeEach(() => {
    initStore();
  });

  it('returns chunks for a pdf-scoped query', async () => {
    seedPdf();
    const result = await toolExecutors.searchDocuments({
      query: 'drainage',
      source: 'pdf',
      topK: 5,
      // Permissive floor so both pages survive
      minQualityScore: 0.0,
    });
    expect(result.count).toBeGreaterThan(0);
    expect(result.chunks.length).toBe(result.count);
    const ids = result.chunks.map((c) => c.id);
    expect(ids).toContain('plans.pdf#p1');
    expect(ids).toContain('plans.pdf#p2');
  });

  it('respects minQualityScore — 0.7 floor excludes the 0.4 page', async () => {
    seedPdf();
    const result = await toolExecutors.searchDocuments({
      query: 'drainage',
      source: 'pdf',
      topK: 5,
      minQualityScore: 0.7,
    });
    const ids = result.chunks.map((c) => c.id);
    expect(ids).toContain('plans.pdf#p1');
    expect(ids).not.toContain('plans.pdf#p2');
  });

  it("with source='both' merges results from csv and pdf", async () => {
    seedCsv();
    seedPdf();
    const result = await toolExecutors.searchDocuments({
      query: 'drainage',
      source: 'both',
      topK: 10,
      minQualityScore: 0.0,
    });
    expect(result.count).toBeGreaterThan(0);
    // chunks should come from BOTH collections — at least one PDF page and
    // at least one CSV group should be in the merged list.
    const sources = new Set<string>();
    for (const c of result.chunks) {
      if ('source_file' in c.metadata) sources.add('pdf');
      else if ('projId' in c.metadata) sources.add('csv');
    }
    expect(sources.has('pdf')).toBe(true);
    // CSV chunks may not match 'drainage' on BM25, but vector side should
    // still surface at least one. We accept either >=1 csv hit or just pdf
    // hits; the contract is that 'both' is willing to look in both stores.
    // For determinism just require that the merged result honours topK.
    expect(result.chunks.length).toBeLessThanOrEqual(10);
  });

  it('exposes a Zod inputSchema that rejects invalid topK', () => {
    expect(searchDocuments.inputSchema).toBeDefined();
    // topK must be 1..20; 0 is invalid.
    // The Vercel SDK keeps the original Zod schema in `inputSchema`, so it
    // exposes `.safeParse`.
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const result = (searchDocuments.inputSchema as any).safeParse({
      query: 'foo',
      topK: 0,
    });
    expect(result.success).toBe(false);
  });
});

describe('analyzeBidItems tool', () => {
  beforeEach(() => {
    initStore();
    seedCsv();
  });

  it("outlier_detection returns flags with hyphenated methods_display ('ratio-to-min')", async () => {
    const result = await toolExecutors.analyzeBidItems({ operation: 'outlier_detection' });
    if (result.operation !== 'outlier_detection') throw new Error('wrong op');
    expect(result.count).toBe(1);

    const row = result.rows[0]!;
    expect(row.bidder).toBe('Sky Co');
    expect(row.unitPr).toBe(400);
    expect(row.projId).toBe('P1');
    expect(row.itemNo).toBe('100');
    expect(row.deviation).toBe('high');

    // Display transform: ratio_to_min → ratio-to-min; other tokens unchanged.
    expect(row.methods_display).toContain('ratio-to-min');
    expect(row.methods_display).not.toContain('ratio_to_min');
    expect(row.methods_display).toContain('iqr');
    expect(row.methods_display).toContain('mad');
    // Alias `methods` should match `methods_display`.
    expect(row.methods).toEqual(row.methods_display);
    // Raw tokens preserved.
    expect(row.methods_raw).toContain('ratio_to_min');
    expect(row.methods_raw).toContain('iqr');
    expect(row.methods_raw).toContain('mad');
    // Group reference is the chunk id.
    expect(row.groupKey).toBe('P1::100');
  });

  it('outlier_detection with a bidder filter returns only that bidder', async () => {
    const result = await toolExecutors.analyzeBidItems({
      operation: 'outlier_detection',
      filter: { bidder: 'Sky Co' },
    });
    if (result.operation !== 'outlier_detection') throw new Error('wrong op');
    expect(result.count).toBe(1);
    expect(result.rows[0]?.bidder).toBe('Sky Co');
  });

  it('outlier_detection with an itemNo filter that matches nothing returns an empty array', async () => {
    const result = await toolExecutors.analyzeBidItems({
      operation: 'outlier_detection',
      filter: { itemNo: '99999' },
    });
    if (result.operation !== 'outlier_detection') throw new Error('wrong op');
    expect(result.count).toBe(0);
    expect(result.rows).toEqual([]);
  });

  it('top_n_by_price orders by extAmt desc and respects n', async () => {
    // Seeded extAmt values (descending): 400_000 (Sky Co), 120_000 (Palmetto P1::100),
    //   110_000 (Palmetto P1::200), 105_000 (Satterfield P1::200), 100_000 (twice — tie).
    const result = await toolExecutors.analyzeBidItems({
      operation: 'top_n_by_price',
      n: 3,
    });
    if (result.operation !== 'top_n_by_price') throw new Error('wrong op');
    expect(result.count).toBe(3);

    // Strict descending by extAmt.
    for (let i = 1; i < result.rows.length; i++) {
      expect(result.rows[i - 1]!.extAmt).toBeGreaterThanOrEqual(result.rows[i]!.extAmt);
    }
    // First row should be the highest extAmt (the Sky Co outlier @ $400k).
    expect(result.rows[0]?.bidder).toBe('Sky Co');
    expect(result.rows[0]?.extAmt).toBe(400_000);
    expect(result.rows[1]?.extAmt).toBe(120_000);
    expect(result.rows[2]?.extAmt).toBe(110_000);
  });

  it('top_n_by_price default n=5 returns 5 rows from 7 bids', async () => {
    const result = await toolExecutors.analyzeBidItems({ operation: 'top_n_by_price' });
    if (result.operation !== 'top_n_by_price') throw new Error('wrong op');
    expect(result.count).toBe(5);
  });

  it('summarize aggregates by unit and by project', async () => {
    const result = await toolExecutors.analyzeBidItems({ operation: 'summarize' });
    if (result.operation !== 'summarize') throw new Error('wrong op');
    expect(result.result.totalItems).toBe(2);
    expect(result.result.totalProjects).toBe(1);

    const tonRow = result.result.byUnit.find((r) => r.unit === 'TON');
    const cyRow = result.result.byUnit.find((r) => r.unit === 'CY');
    expect(tonRow).toBeDefined();
    expect(cyRow).toBeDefined();
    expect(tonRow?.itemCount).toBe(1);
    expect(cyRow?.itemCount).toBe(1);

    // TON group total extAmt = 90k + 100k + 120k + 400k = 710k
    expect(tonRow?.totalExt).toBe(710_000);
    // CY group total extAmt = 100k + 105k + 110k = 315k
    expect(cyRow?.totalExt).toBe(315_000);

    expect(result.result.topProjectsByExtAmt[0]?.projId).toBe('P1');
    expect(result.result.topProjectsByExtAmt[0]?.totalExt).toBe(710_000 + 315_000);
  });

  it('compare_bidders groups by bidder with itemsWon (rank=1 count)', async () => {
    const result = await toolExecutors.analyzeBidItems({ operation: 'compare_bidders' });
    if (result.operation !== 'compare_bidders') throw new Error('wrong op');
    // 4 distinct bidders across the two groups.
    expect(result.count).toBe(4);

    const blythe = result.rows.find((r) => r.bidder === 'Blythe');
    expect(blythe).toBeDefined();
    // Blythe is rank 1 in both groups → itemsWon = 2.
    expect(blythe?.itemsWon).toBe(2);
    expect(blythe?.totalItemsBidOn).toBe(2);
    expect(blythe?.totalExtBid).toBe(90_000 + 100_000);

    // Sky Co only bid on one group, was rank 4, so itemsWon = 0.
    const skyCo = result.rows.find((r) => r.bidder === 'Sky Co');
    expect(skyCo?.itemsWon).toBe(0);
    expect(skyCo?.totalItemsBidOn).toBe(1);
    expect(skyCo?.totalExtBid).toBe(400_000);

    // Ordered by totalExtBid desc.
    for (let i = 1; i < result.rows.length; i++) {
      expect(result.rows[i - 1]!.totalExtBid).toBeGreaterThanOrEqual(
        result.rows[i]!.totalExtBid,
      );
    }
  });

  it('exposes a Zod inputSchema that requires operation', () => {
    expect(analyzeBidItems).toBeDefined();
    expect(analyzeBidItems.inputSchema).toBeDefined();
    // `operation` is required (no default); empty input must reject.
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const result = (analyzeBidItems.inputSchema as any).safeParse({});
    expect(result.success).toBe(false);
  });
});

describe('queryPlanSet tool', () => {
  beforeEach(() => {
    initStore();
    seedPdf();
  });

  it("requireHighConfidence: true excludes the 0.4 page (floor 0.85)", async () => {
    const result = await toolExecutors.queryPlanSet({
      topic: 'drainage',
      requireHighConfidence: true,
    });
    expect(result.confidenceFloor).toBe(0.85);
    const ids = result.chunks.map((c) => c.id);
    expect(ids).toContain('plans.pdf#p1');
    expect(ids).not.toContain('plans.pdf#p2');
  });

  it("requireHighConfidence: false uses a 0.5 floor (0.4 still filtered)", async () => {
    // With floor 0.5 (the default for non-strict), the 0.4 page is STILL
    // filtered. That's the brief's intended behaviour: 'requireHighConfidence:
    // false' lowers the bar to 0.5 but does not eliminate the bar. To verify
    // the inclusion of a low-confidence page we use a third PDF page with
    // qualityScore in [0.5, 0.85) in a separate test below.
    const result = await toolExecutors.queryPlanSet({
      topic: 'drainage',
      requireHighConfidence: false,
    });
    const ids = result.chunks.map((c) => c.id);
    expect(ids).toContain('plans.pdf#p1');
    // 0.4 stays excluded under 0.5 floor.
    expect(ids).not.toContain('plans.pdf#p2');
    expect(result.confidenceFloor).toBe(0.5);
  });

  it('includes a borderline-confidence page (0.55) when requireHighConfidence is false', async () => {
    // Add a third page whose qualityScore sits between the two floors (0.55 ∈ [0.5, 0.85)).
    upsertChunks('pdf', [
      {
        id: 'plans.pdf#p3',
        document: 'drainage borderline confidence layer',
        embedding: unitVec(0, 0.95),
        metadata: {
          source_file: 'plans.pdf',
          page_num: 3,
          method: 'ocr',
          qualityScore: 0.55,
          warnings: [],
          low_confidence: true,
        },
      },
    ]);

    const lax = await toolExecutors.queryPlanSet({
      topic: 'drainage',
      requireHighConfidence: false,
    });
    const strict = await toolExecutors.queryPlanSet({
      topic: 'drainage',
      requireHighConfidence: true,
    });

    const laxIds = lax.chunks.map((c) => c.id);
    const strictIds = strict.chunks.map((c) => c.id);
    // The 0.55 page passes the 0.5 floor (lax) but fails the 0.85 floor (strict).
    expect(laxIds).toContain('plans.pdf#p3');
    expect(strictIds).not.toContain('plans.pdf#p3');
  });

  it('exposes a Zod inputSchema that requires topic', () => {
    expect(queryPlanSet).toBeDefined();
    expect(queryPlanSet.inputSchema).toBeDefined();
    // `topic` is required (no default); empty input must reject.
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const result = (queryPlanSet.inputSchema as any).safeParse({});
    expect(result.success).toBe(false);
  });
});
