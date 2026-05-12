/**
 * Hybrid retrieval tests (brief §Vector Store & Retrieval, plan §4 step 6 §6).
 *
 * Coverage:
 *  - `minQualityScore` filter: with a high floor (0.7), the low-quality chunk
 *    is excluded; with the floor disabled (0.0), both chunks are present.
 *  - RRF math: a chunk that's #1 in BOTH BM25 and the vector list scores
 *    strictly higher than a chunk that's #1 in only one of them.
 *  - Embeddings are MOCKED via the `embedQuery` argument — no OpenAI call.
 *
 * The mock vectors are crafted so the dot product orders results the same
 * way as the BM25 keyword match — both lists agree on "asphalt" being
 * relevant, which is the realistic case. The RRF-only test uses three
 * chunks where the two retrieval signals disagree about ranking to verify
 * fusion behaviour.
 */
import { beforeEach, describe, expect, it } from 'vitest';
import {
  initStore,
  upsertChunks,
  getAllChunks,
} from '../src/store/chroma.js';
import { buildBm25Index } from '../src/store/bm25.js';
import { hybridSearch } from '../src/store/retrieval.js';

/** Build a Float32Array filled with one component "on" — keeps cosine math obvious. */
function unitVec(dim: number, hotIndex: number, magnitude = 1): Float32Array {
  const v = new Float32Array(dim);
  if (hotIndex >= 0 && hotIndex < dim) v[hotIndex] = magnitude;
  return v;
}

/** Make a 1536-dim vec with two hot components — controls similarity to query vectors. */
function twoHotVec(
  dim: number,
  i1: number,
  v1: number,
  i2: number,
  v2: number,
): Float32Array {
  const v = new Float32Array(dim);
  if (i1 >= 0 && i1 < dim) v[i1] = v1;
  if (i2 >= 0 && i2 < dim) v[i2] = v2;
  return v;
}

/**
 * Build a vector with `alongQuery` on axis 0 (the query axis) and
 * `orthogonal` on axis 1 (a non-query axis). Cosine with `unitVec(dim, 0, 1)`
 * is `alongQuery / sqrt(alongQuery^2 + orthogonal^2)`, so a bigger
 * orthogonal component DECREASES similarity. This gives us a clean knob to
 * differentiate chunks on the vector side without confusing BM25.
 */
function vecWithSimilarity(
  dim: number,
  alongQuery: number,
  orthogonal: number,
): Float32Array {
  return twoHotVec(dim, 0, alongQuery, 1, orthogonal);
}

const DIM = 1536;

describe('hybridSearch', () => {
  beforeEach(() => {
    initStore();
  });

  it('filters out chunks below minQualityScore (0.7 excludes the low-quality chunk)', async () => {
    // Two chunks, both about asphalt — same vocabulary so BM25 likes them
    // both. The query embedding is aligned with the same vector axis as both
    // chunks, so the vector side likes them both. The DIFFERENCE between
    // them is the qualityScore in metadata.
    const highQ = {
      id: 'g::high',
      document:
        'ASPHALT SURFACE COURSE — high-quality bid item with confirmed pricing',
      embedding: unitVec(DIM, 0, 1),
      metadata: { qualityScore: 0.9, label: 'high' },
    };
    const lowQ = {
      id: 'g::low',
      document:
        'ASPHALT BASE COURSE — low-quality bid item with uncertain pricing',
      embedding: unitVec(DIM, 0, 0.9),
      metadata: { qualityScore: 0.3, label: 'low' },
    };
    upsertChunks('csv', [highQ, lowQ]);

    // Mock query vector aligned with axis 0 → both chunks score positive
    // similarity, high-quality slightly higher.
    const queryVec = unitVec(DIM, 0, 1);

    // High floor: only the high-quality chunk survives.
    const highFloor = await hybridSearch({
      query: 'asphalt items',
      collection: 'csv',
      minQualityScore: 0.7,
      topK: 5,
      embedQuery: async () => queryVec,
    });
    const ids = highFloor.map((r) => r.id);
    expect(ids).toContain('g::high');
    expect(ids).not.toContain('g::low');
  });

  it('keeps both chunks when minQualityScore is 0.0', async () => {
    const highQ = {
      id: 'g::high',
      document:
        'ASPHALT SURFACE COURSE — high-quality bid item with confirmed pricing',
      embedding: unitVec(DIM, 0, 1),
      metadata: { qualityScore: 0.9 },
    };
    const lowQ = {
      id: 'g::low',
      document:
        'ASPHALT BASE COURSE — low-quality bid item with uncertain pricing',
      embedding: unitVec(DIM, 0, 0.9),
      metadata: { qualityScore: 0.3 },
    };
    upsertChunks('csv', [highQ, lowQ]);

    const queryVec = unitVec(DIM, 0, 1);

    const all = await hybridSearch({
      query: 'asphalt items',
      collection: 'csv',
      minQualityScore: 0.0,
      topK: 5,
      embedQuery: async () => queryVec,
    });
    const ids = all.map((r) => r.id);
    expect(ids).toContain('g::high');
    expect(ids).toContain('g::low');
    expect(all).toHaveLength(2);
  });

  it('RRF: a chunk that ranks #1 in both lists scores strictly higher than one ranked #1 in only one', async () => {
    // We construct three chunks with DETERMINISTIC, INDEPENDENT control over
    // each ranking signal:
    //
    //   - `bothTop`: contains the BM25-distinguishing rare term "rarewordA"
    //     AND has the strongest vector alignment.
    //   - `bm25Top`: contains "rarewordA" but has a weaker vector alignment.
    //   - `vecTop`: does NOT contain "rarewordA" (BM25 ignores it) but has
    //     the strongest vector alignment of the three.
    //
    // To avoid clashing with my intent: actually I want `bothTop` to be
    // FIRST in BOTH lists. So:
    //
    //   BM25 ranking (term: "rarewordA"):
    //     bothTop has it twice  (tf=2)
    //     bm25Top has it once   (tf=1)
    //     vecTop  does not      (excluded from results)
    //   ⇒ Rank: bothTop=1, bm25Top=2, vecTop=absent
    //
    //   Vector ranking (cosine with query vec at axis 0):
    //     bothTop has embedding[0] = 1.0  → cos=1.0 → rank 1
    //     vecTop  has embedding[0] = 0.9  → cos=0.9 → rank 2
    //     bm25Top has embedding[0] = 0.5  → cos=0.5 → rank 3
    //
    //   RRF (k=60) scores:
    //     bothTop = 1/(60+1) + 1/(60+1) = 2/61 ≈ 0.03279
    //     bm25Top = 1/(60+2) + 1/(60+3) = 1/62 + 1/63 ≈ 0.03200
    //     vecTop  = 0       + 1/(60+2) = 1/62        ≈ 0.01613
    //
    // bothTop strictly > the other two: this is the property we want to assert.
    //
    // Uniqueness of "rarewordA" means BM25 IDF actually fires (not every doc
    // has it). The shared "filler" tokens add corpus mass without disturbing
    // the relative ranking on the rare term.

    // Cosine sim with queryVec = unitVec(DIM, 0, 1):
    //   bothTop: cos = 1.0 / sqrt(1.0^2 + 0.0^2) = 1.0          (rank 1)
    //   vecTop:  cos = 1.0 / sqrt(1.0^2 + 0.5^2) ≈ 0.894         (rank 2)
    //   bm25Top: cos = 1.0 / sqrt(1.0^2 + 1.0^2) ≈ 0.707         (rank 3)
    // Differentiation via orthogonal axis 1 — magnitude alone (without an
    // orthogonal component) tied because cosine normalises.
    const bothTop = {
      id: 'g::bothTop',
      document: 'rarewordA rarewordA filler filler tokens',
      embedding: vecWithSimilarity(DIM, 1.0, 0.0),
      metadata: { qualityScore: 0.9 },
    };
    const bm25Top = {
      id: 'g::bm25Top',
      document: 'rarewordA filler filler tokens corpus',
      embedding: vecWithSimilarity(DIM, 1.0, 1.0),
      metadata: { qualityScore: 0.9 },
    };
    const vecTop = {
      id: 'g::vecTop',
      // No "rarewordA" → BM25 returns this with score 0, i.e. NOT in hits.
      document: 'completely different filler tokens corpus stuff',
      embedding: vecWithSimilarity(DIM, 1.0, 0.5),
      metadata: { qualityScore: 0.9 },
    };

    upsertChunks('csv', [bothTop, bm25Top, vecTop]);

    // Query vector aligned with axis 0 only — vector ranking is determined
    // by the embedding[0] magnitude on each chunk.
    const queryVec = unitVec(DIM, 0, 1);

    // Disable the quality filter entirely so it can't shadow the RRF check.
    const results = await hybridSearch({
      query: 'rarewordA',
      collection: 'csv',
      minQualityScore: 0.0,
      topK: 5,
      embedQuery: async () => queryVec,
    });

    // All three chunks should appear in the fused result (vecTop is missing
    // from BM25 but present from the vector side; bm25Top and bothTop are in
    // both).
    expect(results).toHaveLength(3);

    const byId = new Map(results.map((r) => [r.id, r] as const));
    const bt = byId.get('g::bothTop');
    const bm = byId.get('g::bm25Top');
    const vt = byId.get('g::vecTop');
    if (!bt || !bm || !vt) throw new Error('results missing expected chunks');

    // The defining check: a chunk ranked #1 in BOTH lists scores strictly
    // higher than a chunk ranked #1 in only one list.
    expect(bt.score).toBeGreaterThan(bm.score);
    expect(bt.score).toBeGreaterThan(vt.score);

    // Numeric sanity — RRF math:
    //   bothTop = 2/61 (rank 1 in both lists)
    //   bm25Top = 1/62 + 1/63 (rank 2 in BM25, rank 3 in vector)
    //   vecTop  = 1/62 (rank 2 in vector only)
    expect(bt.score).toBeCloseTo(2 / 61, 6);
    expect(vt.score).toBeCloseTo(1 / 62, 6);

    // And the results array is sorted descending by score, so bothTop is
    // the top result.
    expect(results[0]?.id).toBe('g::bothTop');
  });

  it('uses a pre-built BM25 index when provided (no rebuild)', async () => {
    const c1 = {
      id: 'g::c1',
      document: 'asphalt surface',
      embedding: unitVec(DIM, 0, 1),
      metadata: { qualityScore: 0.9 },
    };
    const c2 = {
      id: 'g::c2',
      document: 'concrete pavement',
      embedding: unitVec(DIM, 0, 0.5),
      metadata: { qualityScore: 0.9 },
    };
    upsertChunks('csv', [c1, c2]);
    const idx = buildBm25Index(getAllChunks('csv'));

    const results = await hybridSearch({
      query: 'asphalt',
      collection: 'csv',
      minQualityScore: 0.0,
      topK: 5,
      bm25Index: idx,
      embedQuery: async () => unitVec(DIM, 0, 1),
    });

    expect(results.length).toBeGreaterThan(0);
    // 'asphalt surface' should rank above 'concrete pavement' in both signals.
    expect(results[0]?.id).toBe('g::c1');
  });

  it('returns [] for an empty store', async () => {
    const results = await hybridSearch({
      query: 'anything',
      collection: 'csv',
      minQualityScore: 0.0,
      topK: 5,
      embedQuery: async () => unitVec(DIM, 0, 1),
    });
    expect(results).toEqual([]);
  });

  it('returns [] for an empty query', async () => {
    upsertChunks('csv', [
      {
        id: 'g::any',
        document: 'foo',
        embedding: unitVec(DIM, 0, 1),
        metadata: { qualityScore: 0.9 },
      },
    ]);
    const results = await hybridSearch({
      query: '   ',
      collection: 'csv',
      minQualityScore: 0.0,
      topK: 5,
      embedQuery: async () => unitVec(DIM, 0, 1),
    });
    expect(results).toEqual([]);
  });
});
