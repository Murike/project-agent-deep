/**
 * Hybrid retrieval — BM25 + dense vectors fused with Reciprocal Rank Fusion.
 *
 * (Plan §4 step 6, §5; brief §Vector Store & Retrieval.)
 *
 * Pipeline:
 *   1. BM25 keyword search returns top (topK * 4) ids ranked by BM25 score.
 *   2. Embed the query, vector-search Chroma for the top (topK * 4) ids
 *      ranked by cosine similarity.
 *   3. Combine both ranked lists via Reciprocal Rank Fusion (RRF) with k = 60:
 *
 *          score(id) = Σ_lists  1 / (k + rank_in_list(id))
 *
 *      where `rank_in_list` is the 1-based rank of `id` in that list, and the
 *      sum is over the lists that contain `id`. Ids absent from a list
 *      contribute 0 from that list. RRF is rank-based, so the scale
 *      mismatch between BM25 scores (unbounded, ~0..tens) and cosine
 *      similarities ([-1, 1]) is irrelevant — only ordering matters.
 *
 *   4. Sort by combined RRF score, descending.
 *   5. Filter out chunks whose `metadata.qualityScore` is below
 *      `minQualityScore` (default 0.6 — the spec's threshold). Chunks
 *      missing a numeric qualityScore are kept (treated as "1.0" /
 *      unconstrained).
 *   6. Slice to `topK` (default 5).
 *
 * ---
 * Why k = 60?
 *
 * RRF's `k` damps the impact of items ranked far down a list. Cormack et al.
 * (2009) found k = 60 a robust choice across heterogeneous IR systems; it's
 * what every modern hybrid-retrieval system uses by default (Pinecone, Vespa,
 * LangChain). It's not a hyperparameter we need to tune.
 *
 * ---
 * `topK * 4` candidate width:
 *
 * We pull 4× more candidates per list than we finally return because RRF can
 * favor an id that's mid-ranked in both lists over an id that's top-ranked in
 * only one. The 4× factor was the brief's implicit default in the plan
 * §5 pseudocode and matches common practice. Cheap on small corpora.
 *
 * ---
 * Quality-score filter timing:
 *
 * We filter AFTER fusion, not before. Filtering before would corrupt the
 * ranks fed into RRF — an id whose rank-1 list slot got filtered out would
 * promote weaker matches. Post-fusion filtering is the standard approach.
 */
import { embed } from '../embeddings.js';
import {
  buildBm25Index,
  bm25Search,
  type Bm25Index,
} from './bm25.js';
import {
  type CollectionName,
  getAllChunks,
  getChunkById,
  queryByEmbedding,
} from './chroma.js';

/** RRF damping constant. Cormack et al. 2009; default in modern hybrid IR. */
const RRF_K = 60;

/** Candidate-width multiplier per list before fusion. */
const CANDIDATE_MULTIPLIER = 4;

/** Default topK if the caller doesn't specify. */
const DEFAULT_TOP_K = 5;

/** Default quality-score floor (matches brief §OCR threshold and §SearchDocuments tool). */
const DEFAULT_MIN_QUALITY_SCORE = 0.6;

/** Public result row: chunk + fused score. */
export interface HybridResult {
  id: string;
  document: string;
  metadata: Record<string, unknown>;
  score: number;
}

/** Arguments accepted by `hybridSearch`. */
export interface HybridSearchArgs {
  /** Natural-language query. Tokenized for BM25, embedded for the vector side. */
  query: string;
  /** Which collection to search ('csv' for bid groups, 'pdf' for plan pages). */
  collection: CollectionName;
  /** Final result count. Default 5. */
  topK?: number;
  /** Drop chunks with `metadata.qualityScore` strictly less than this. Default 0.6. */
  minQualityScore?: number;
  /**
   * Optional embedding override used by tests to bypass the OpenAI call.
   * When provided, `embed(query)` is NOT invoked; the override is used
   * directly. Not part of the brief's public surface — exists so the test
   * suite can be hermetic.
   */
  embedQuery?: (text: string) => Promise<Float32Array>;
  /**
   * Optional pre-built BM25 index. If omitted, `hybridSearch` builds one over
   * `getAllChunks(collection)` on every call. Passing a pre-built index is
   * the right choice for repeated queries on a static corpus (the CLI ingest
   * lifecycle: build once at startup, reuse for every REPL query).
   */
  bm25Index?: Bm25Index;
}

/**
 * The RRF formula, parametrised:
 *
 *   score(id) = Σ_over_lists [ id ∈ list ? 1 / (k + rank_in_list(id)) : 0 ]
 *
 * `rank_in_list` is 1-based (the rank-1 element contributes `1 / (k + 1)`).
 *
 * Returns a Map<id, fused-score>. The caller sorts by descending value.
 */
function reciprocalRankFusion(
  lists: Array<Array<{ id: string }>>,
  k: number,
): Map<string, number> {
  const scores = new Map<string, number>();
  for (const list of lists) {
    for (let i = 0; i < list.length; i++) {
      const entry = list[i];
      if (!entry) continue;
      const rank1Based = i + 1;
      const contribution = 1 / (k + rank1Based);
      scores.set(entry.id, (scores.get(entry.id) ?? 0) + contribution);
    }
  }
  return scores;
}

/**
 * Apply the qualityScore filter.
 *
 * Chunks without a numeric `qualityScore` in metadata are kept — we treat
 * "no score" as "no constraint" (effectively 1.0). Setting `minQualityScore`
 * to 0 disables the filter entirely.
 */
function passesQualityFilter(
  metadata: Record<string, unknown>,
  minQualityScore: number,
): boolean {
  if (minQualityScore <= 0) return true;
  const score = metadata.qualityScore;
  if (typeof score !== 'number') return true; // no score → no constraint
  return score >= minQualityScore;
}

/**
 * Run a hybrid BM25 + vector search and fuse the results.
 *
 * Returns at most `topK` rows, sorted by descending RRF score. The store
 * (`initStore()` + `upsertChunks(...)`) must already be populated; otherwise
 * the result is `[]`.
 */
export async function hybridSearch(args: HybridSearchArgs): Promise<HybridResult[]> {
  const {
    query,
    collection,
    topK = DEFAULT_TOP_K,
    minQualityScore = DEFAULT_MIN_QUALITY_SCORE,
  } = args;

  if (typeof query !== 'string' || query.trim() === '') return [];
  if (topK <= 0) return [];

  const candidateWidth = topK * CANDIDATE_MULTIPLIER;

  // --- BM25 side ---
  const bm25Index = args.bm25Index ?? buildBm25Index(getAllChunks(collection));
  const bmHits = bm25Search(bm25Index, query, candidateWidth);

  // --- Dense side ---
  const embedFn = args.embedQuery ?? embed;
  const queryVec = await embedFn(query);
  const vecHits = queryByEmbedding(collection, queryVec, candidateWidth);

  // --- Fuse via RRF ---
  // RRF is rank-only, so we strip the per-list scores before fusing.
  const fused = reciprocalRankFusion([bmHits, vecHits], RRF_K);

  // --- Materialise results, apply quality filter, sort, slice ---
  const rows: HybridResult[] = [];
  for (const [id, score] of fused.entries()) {
    const chunk = getChunkById(collection, id);
    if (!chunk) continue; // shouldn't happen unless the store mutated mid-query
    if (!passesQualityFilter(chunk.metadata, minQualityScore)) continue;
    rows.push({
      id: chunk.id,
      document: chunk.document,
      metadata: chunk.metadata,
      score,
    });
  }
  rows.sort((a, b) => b.score - a.score);
  return rows.slice(0, topK);
}
