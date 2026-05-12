/**
 * Vector store — in-memory cosine-similarity over Float32Array.
 *
 * ---
 * Why option 3 (in-memory) and not Chroma server (option 1) or persistent
 * client (option 2)? See plan §8.1 decision matrix.
 *
 * Investigated each path before committing:
 *
 *  - Option 1 (HTTP Chroma server): `chromadb@3.4.3` ships a `chroma run`
 *    binary that DOES boot cleanly (verified). But it requires either (a) a
 *    second terminal, or (b) the app to spawn-and-manage a subprocess. (a)
 *    breaks the "fresh-clone -> working in <5 min" spec target unless the user
 *    reads the README carefully. (b) makes tests flaky because the server
 *    takes ~3s to come up and isn't trivially terminated on test failure.
 *    More importantly: tests cannot share a single server process safely
 *    across vitest's parallel workers without port collisions, and spinning
 *    up a separate server per worker is wasteful.
 *
 *  - Option 2 (persistent client / `persistDirectory`): the chromadb@3.x JS
 *    client surface (see `node_modules/chromadb/dist/chromadb.d.ts:
 *    ChromaClientArgs`) only documents `host`/`port`/`ssl`/`tenant`/`database`
 *    plus a deprecated `path` for the HTTP path. There is no embedded /
 *    in-process backend in the JS client — the JS client is a thin REST
 *    wrapper over a server (Rust or Python). So option 2 reduces to option 1.
 *
 *  - Option 3 (in-memory): one file, zero infrastructure, hermetic tests,
 *    fresh-clone boot is one `npm install` away from running. Cosine over a
 *    few hundred 1536-dim vectors is microseconds — far below noise.
 *
 * Decision: option 3. Public API mirrors what `chromadb`'s `getOrCreateCollection`,
 * `Collection.upsert`, and `Collection.query` provide so a swap to a real
 * Chroma server later is mechanical — only the implementation of these
 * three free functions has to change, not their callers.
 *
 * ---
 * Metadata convention:
 *
 *  - The Chroma JS `Metadata` type (file 1244ish in chromadb.d.ts) accepts
 *    `Record<string, boolean | number | string | SparseVector | boolean[] |
 *    number[] | string[] | null>`. It does NOT accept nested objects or
 *    object arrays — `bids: BidEntry[]` from Step 3 would fail.
 *  - For API parity we store the metadata as-passed (no flattening). The
 *    caller (Step 5 wire-up) is responsible for stringifying nested fields
 *    before insertion if/when this is swapped to a real Chroma client. The
 *    in-memory store doesn't care — it just passes the object through.
 *
 * The store is process-local. `initStore()` wipes any previous state, which
 * matches the "fresh ingest at startup" CLI lifecycle described in plan §9.
 */

/** Stored record — id, original document text, vector, metadata. */
interface StoredRecord {
  id: string;
  document: string;
  embedding: Float32Array;
  metadata: Record<string, unknown>;
}

/** Discriminated collection name — we only ever have two. */
export type CollectionName = 'csv' | 'pdf';

/** Single per-collection map keyed by id. */
type CollectionState = Map<string, StoredRecord>;

/**
 * The two collections live in a single module-level object. `initStore()`
 * resets both; callers don't otherwise see the structure.
 */
let store: { csv: CollectionState; pdf: CollectionState } | null = null;

function ensureInitialized(): { csv: CollectionState; pdf: CollectionState } {
  if (!store) {
    throw new Error(
      'Store not initialized — call initStore() before using upsert/query/get.',
    );
  }
  return store;
}

/**
 * Initialise (or reset) the two collections. Idempotent — calling again
 * clears prior state. The CLI ingest path calls this once at startup.
 */
export function initStore(): void {
  store = { csv: new Map(), pdf: new Map() };
}

/** Public chunk-shape for inserts. Matches the rest of the pipeline. */
export interface UpsertChunk {
  id: string;
  document: string;
  embedding: Float32Array;
  metadata: Record<string, unknown>;
}

/**
 * Insert or replace records in a collection. Existing ids are overwritten.
 * No-op for an empty array.
 */
export function upsertChunks(
  collection: CollectionName,
  chunks: UpsertChunk[],
): void {
  const s = ensureInitialized();
  const coll = s[collection];
  for (const c of chunks) {
    coll.set(c.id, {
      id: c.id,
      document: c.document,
      embedding: c.embedding,
      metadata: c.metadata,
    });
  }
}

/**
 * Cosine similarity between two equal-length Float32Arrays.
 *
 * Returns 0 when either vector has zero norm (degenerate input) — keeps the
 * caller from having to special-case NaN. Returns -1..1 otherwise.
 */
function cosineSim(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length) {
    throw new Error(
      `cosineSim: vector length mismatch (${a.length} vs ${b.length})`,
    );
  }
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i] ?? 0;
    const y = b[i] ?? 0;
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  if (na === 0 || nb === 0) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

/**
 * `where`-clause matcher for the in-memory store. Supports the same shape as
 * Chroma's basic filter: `{ field: literal }` requires `metadata[field] === literal`.
 *
 * Operator filters (`$eq`, `$in`, `$gte`, etc.) and logical compositions
 * (`$and`, `$or`) are NOT implemented — they aren't used by the current
 * pipeline. Add as needed when a caller demands them; until then keeping the
 * surface small avoids divergence from Chroma's semantics.
 */
function matchesWhere(
  metadata: Record<string, unknown>,
  where: Record<string, unknown> | undefined,
): boolean {
  if (!where) return true;
  for (const [key, expected] of Object.entries(where)) {
    if (metadata[key] !== expected) return false;
  }
  return true;
}

/**
 * One result row from `queryByEmbedding`. `score` is cosine similarity in
 * [-1, 1]; higher = closer. Chroma returns `distance` (1 - cos) by default
 * for cosine spaces, but for the in-memory store similarity is more natural
 * and the caller (retrieval.ts) uses only the ranking, not the absolute value.
 */
export interface QueryResultRow {
  id: string;
  document: string;
  metadata: Record<string, unknown>;
  score: number;
}

/**
 * Brute-force vector search: cosine-rank every record in `collection`,
 * optionally filter via `where`, then take the top `topK` by similarity.
 *
 * For the sample (~20 CSV groups + a few-dozen PDF pages) this is microseconds.
 * If the corpus ever grows past ~10k entries, swap in HNSW or hand off to
 * an actual Chroma server.
 */
export function queryByEmbedding(
  collection: CollectionName,
  embedding: Float32Array,
  topK: number,
  where?: Record<string, unknown>,
): QueryResultRow[] {
  const s = ensureInitialized();
  const coll = s[collection];
  if (coll.size === 0 || topK <= 0) return [];

  const scored: QueryResultRow[] = [];
  for (const rec of coll.values()) {
    if (!matchesWhere(rec.metadata, where)) continue;
    scored.push({
      id: rec.id,
      document: rec.document,
      metadata: rec.metadata,
      score: cosineSim(embedding, rec.embedding),
    });
  }
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, topK);
}

/** Read-only view of a stored chunk, exposed to BM25 (which doesn't need the embedding). */
export interface StoredChunkView {
  id: string;
  document: string;
  metadata: Record<string, unknown>;
}

/**
 * Return every chunk currently in `collection`. Used by `bm25.ts` to build an
 * in-memory text index over the same set of documents Chroma stores. Order is
 * insertion order (Map iteration order in V8 is insertion-preserving).
 */
export function getAllChunks(collection: CollectionName): StoredChunkView[] {
  const s = ensureInitialized();
  const coll = s[collection];
  const out: StoredChunkView[] = [];
  for (const rec of coll.values()) {
    out.push({ id: rec.id, document: rec.document, metadata: rec.metadata });
  }
  return out;
}

/** Get a single chunk by id, or undefined. Convenience for tests / debug. */
export function getChunkById(
  collection: CollectionName,
  id: string,
): StoredChunkView | undefined {
  const s = ensureInitialized();
  const rec = s[collection].get(id);
  if (!rec) return undefined;
  return { id: rec.id, document: rec.document, metadata: rec.metadata };
}
