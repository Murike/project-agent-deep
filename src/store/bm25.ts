/**
 * BM25 index over chunk documents (plan §4 step 6).
 *
 * Wraps `wink-bm25-text-search` with a tiny, typed surface:
 *  - `buildBm25Index(docs)` — build a one-field index over `document` text.
 *  - `bm25Search(index, query, topK)` — return `Array<{ id, score }>` sorted
 *    by descending BM25 score.
 *
 * Why wink-bm25? It's the dependency the brief calls out, it's pure-JS (no
 * native binaries), and its search returns numerical scores we can feed into
 * Reciprocal Rank Fusion (see retrieval.ts).
 *
 * ---
 * Tokenizer choice (single field, "document"):
 *
 * wink-bm25 requires a tokenizer pipeline (`definePrepTasks`). The brief
 * doesn't dictate the rules — only that the pipeline is BM25 over the
 * embedded text. We use the simplest sensible recipe:
 *
 *  1. Lowercase.
 *  2. Split on whitespace + punctuation (anything that's not a word
 *     character or digit becomes a boundary).
 *  3. Drop tokens of length < 2 (single characters carry no signal and
 *     dominate IDF noise).
 *
 * This is intentionally lighter than wink-nlp's full lemmatize/stem pipeline:
 *  - Our corpus is small (tens to a few hundred docs) so IDF stability
 *    matters more than stem-collapsing variants.
 *  - The text we index is dominated by domain terms ("ASPHALT", "BIDDER",
 *    project IDs, item numbers, dollar figures); aggressive stemming would
 *    corrupt those.
 *  - No external linguistic model means startup is instant and there's no
 *    extra dependency to pin.
 *
 * If precision becomes an issue later, swap in wink-nlp's prep tasks — the
 * tokenizer is the only seam.
 *
 * ---
 * wink-bm25 quirks to be aware of:
 *
 *  - `addDoc` cannot be called after `consolidate`. We consolidate once at
 *    the end of `buildBm25Index` and never expose the engine to outside
 *    mutation; appending requires rebuilding the whole index.
 *  - Document ids are passed to `addDoc(doc, uniqueId)`. We use the chunk
 *    `id` string directly, so `search()` returns `[id, score]` pairs.
 *  - wink-bm25 ships only as CommonJS. We import via the default ESM
 *    interop path; under NodeNext + esModuleInterop this resolves to the
 *    factory function `bm25()`.
 */

// eslint-disable-next-line @typescript-eslint/no-explicit-any
import bm25Factory from 'wink-bm25-text-search';

/** Engine instance produced by the wink-bm25 factory; the lib has no .d.ts. */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type WinkEngine = any;

/** Public, opaque index handle. Carries the engine + the id list for debug. */
export interface Bm25Index {
  /** The underlying wink engine. `null` when the corpus is too small to consolidate (<3 docs). */
  engine: WinkEngine | null;
  /** All ids fed to the index, preserved in insertion order. */
  ids: string[];
}

/** wink-bm25 refuses to consolidate fewer than this many docs. */
const WINK_MIN_DOCS = 3;

/** Tokenize one string into normalized tokens; pure, deterministic. */
function tokenize(text: string): string[] {
  if (typeof text !== 'string' || text === '') return [];
  // \w covers [A-Za-z0-9_]; everything else (punctuation, whitespace, dollar
  // signs, em-dashes) is a boundary. Lowercase to make the match case-
  // insensitive. Drop length-1 tokens (`a`, `i`, `$`, etc.) — they're noise
  // and dominate IDF.
  return text
    .toLowerCase()
    .split(/[^\w]+/u)
    .filter((tok) => tok.length >= 2);
}

/**
 * Build a BM25 index over a set of `{ id, document }` records.
 *
 * Behaviour for edge cases:
 *  - Empty `docs` array → returns an index whose `bm25Search` always returns
 *    `[]` (no engine constructed).
 *  - `docs.length < 3`: wink-bm25 refuses to `consolidate()` and the engine
 *    is unusable, so we ALSO return an empty-search index in that case.
 *    Hybrid retrieval still works — the vector side handles ranking when
 *    BM25 is unavailable. (Realistic deployments have many more chunks; this
 *    branch only matters for unit tests with tiny fixtures and degenerate
 *    one-shot pipelines.)
 *  - Duplicate ids: wink-bm25's `addDoc` would throw; we de-duplicate keeping
 *    the FIRST occurrence and silently ignore later ones. (Callers shouldn't
 *    pass duplicates; this is a guard.)
 */
export function buildBm25Index(
  docs: Array<{ id: string; document: string }>,
): Bm25Index {
  // De-duplicate ids up-front so the count we use for the wink-min check is
  // honest (e.g. if the caller passed the same id twice we don't pretend to
  // have ≥3 distinct docs).
  const uniqueDocs: Array<{ id: string; document: string }> = [];
  const seen = new Set<string>();
  for (const d of docs) {
    if (seen.has(d.id)) continue;
    seen.add(d.id);
    uniqueDocs.push(d);
  }

  if (uniqueDocs.length < WINK_MIN_DOCS) {
    return { engine: null, ids: uniqueDocs.map((d) => d.id) };
  }

  const engine: WinkEngine = bm25Factory();

  // Step 1: define config. Single field weight 1.0 is enough for our purposes.
  engine.defineConfig({ fldWeights: { document: 1 } });

  // Step 2: prep tasks. Our tokenizer takes a string and returns string[]
  // — wink-bm25 only requires the first task accept a string and the last
  // emit a token array, so a single-element pipeline is fine.
  engine.definePrepTasks([tokenize]);

  // Step 3: add docs. Track seen ids so dupes don't trip wink-bm25's
  // internal "already added" check.
  const ids: string[] = [];
  for (const d of uniqueDocs) {
    // wink-bm25 requires the field map shape `{ document: text }`; our
    // single field is "document" per defineConfig above.
    engine.addDoc({ document: d.document }, d.id);
    ids.push(d.id);
  }

  // Step 4: consolidate — required before search(). We've verified there
  // are ≥ WINK_MIN_DOCS docs, so this never throws.
  engine.consolidate();

  return { engine, ids };
}

/**
 * Search the BM25 index. Returns `Array<{ id, score }>` sorted by descending
 * score. wink-bm25 already returns sorted results; we just reshape them.
 *
 * When the index is empty, returns `[]`. When the tokenized query produces
 * zero tokens (e.g. `"!"`), wink-bm25 returns `[]` anyway.
 */
export function bm25Search(
  index: Bm25Index,
  query: string,
  topK: number,
): Array<{ id: string; score: number }> {
  if (!index.engine || index.ids.length === 0 || topK <= 0) return [];

  // wink-bm25's `search(text, limit)` already returns sorted [id, score] pairs.
  // The lib defaults limit to 10 — we pass our own.
  const raw: Array<[string, number]> = index.engine.search(query, topK) as Array<
    [string, number]
  >;

  return raw.map(([id, score]) => ({ id, score }));
}
