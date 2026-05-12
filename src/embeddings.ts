/**
 * OpenAI embeddings — batched, retried, lazy-initialized.
 *
 * Per plan §4 step 6:
 *  - Model: `text-embedding-3-small` (1536 dims) — mandated by the brief.
 *  - Batch size: 64 (the OpenAI API accepts arrays directly).
 *  - Retries: 3 on 429 / transient errors with exponential backoff.
 *  - Lazy client initialization: importing this module does NOT require
 *    `OPENAI_API_KEY`. We only fail (with a friendly message) on the FIRST
 *    call that would actually hit the network. This is what lets the test
 *    suite mock `embed`/`embedMany` without ever needing a real key.
 *
 * Output shape: `Float32Array` (1536 floats per text). The OpenAI SDK returns
 * `number[]`; we convert at the boundary so downstream code uses the typed
 * array. Storage (`src/store/chroma.ts`) re-converts to `number[]` for the
 * Chroma wire format, but the in-process contract is `Float32Array`.
 *
 * `embed("")` is rejected up front — the OpenAI API errors on empty input and
 * the failure is easier to debug here than via an opaque HTTP 400.
 */
import OpenAI from 'openai';

/** OpenAI embedding model, fixed by the brief. */
const EMBEDDING_MODEL = 'text-embedding-3-small';

/** Vector dimension for `text-embedding-3-small`; checked at boundary. */
export const EMBEDDING_DIM = 1536;

/** Batch size for `embedMany`. The OpenAI cap is 2048; 64 keeps each request small and retry-friendly. */
const BATCH_SIZE = 64;

/** Maximum retry attempts on 429 / transient network failures. */
const MAX_RETRIES = 3;

/** Base backoff in ms — doubled each attempt (500, 1000, 2000). */
const BASE_BACKOFF_MS = 500;

/**
 * Lazy-initialised OpenAI client. Module load NEVER throws — only the first
 * call that needs the network does, with a clear message. This is essential
 * for test runs that mock `embed`/`embedMany`.
 */
let cachedClient: OpenAI | null = null;

function getClient(): OpenAI {
  if (cachedClient) return cachedClient;
  const apiKey = process.env.OPENAI_API_KEY;
  if (!apiKey || apiKey.trim() === '') {
    throw new Error(
      'OPENAI_API_KEY is not set. Add it to .env (copy from .env.example) ' +
        'before running embedding calls. The test suite mocks `embed`/`embedMany` ' +
        'so this is only required for live runs.',
    );
  }
  cachedClient = new OpenAI({ apiKey });
  return cachedClient;
}

/** Sleep helper used by the backoff loop. */
function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

/**
 * Heuristic for "should I retry this error?" — treat 429 and transient 5xx /
 * network errors as retryable. The OpenAI SDK exposes `status` on errors; we
 * also accept "RateLimit" anywhere in the message for safety.
 */
function isRetryable(err: unknown): boolean {
  if (err && typeof err === 'object') {
    const e = err as { status?: number; message?: string; code?: string };
    if (typeof e.status === 'number') {
      if (e.status === 429) return true;
      if (e.status >= 500 && e.status < 600) return true;
    }
    const msg = typeof e.message === 'string' ? e.message : '';
    if (/RateLimit|429|ETIMEDOUT|ECONNRESET/i.test(msg)) return true;
    if (e.code === 'ETIMEDOUT' || e.code === 'ECONNRESET') return true;
  }
  return false;
}

/**
 * Call `embeddings.create` with exponential-backoff retries on 429 / transient
 * failures. Throws on the last attempt or on non-retryable errors.
 */
async function createWithRetry(inputs: string[]): Promise<number[][]> {
  let lastErr: unknown = null;
  for (let attempt = 0; attempt < MAX_RETRIES; attempt++) {
    try {
      const client = getClient();
      const resp = await client.embeddings.create({
        model: EMBEDDING_MODEL,
        input: inputs,
      });
      // Sort by index to be safe — the API documents `data` is index-aligned,
      // but the SDK doesn't guarantee it.
      const sorted = [...resp.data].sort((a, b) => a.index - b.index);
      return sorted.map((d) => d.embedding);
    } catch (err) {
      lastErr = err;
      if (!isRetryable(err) || attempt === MAX_RETRIES - 1) throw err;
      const backoff = BASE_BACKOFF_MS * 2 ** attempt;
      await sleep(backoff);
    }
  }
  // Unreachable: the loop either returns or throws. Keep TS happy.
  throw lastErr ?? new Error('embed: exhausted retries');
}

/**
 * Embed a single text. Convenience wrapper around `embedMany`.
 *
 * Rejects empty/whitespace-only input — the OpenAI API would 400, and the
 * pre-flight check makes the failure cause obvious to the caller.
 */
export async function embed(text: string): Promise<Float32Array> {
  if (typeof text !== 'string' || text.trim() === '') {
    throw new Error('embed: input text must be a non-empty string');
  }
  const [vec] = await embedMany([text]);
  if (!vec) throw new Error('embed: no embedding returned');
  return vec;
}

/**
 * Embed a batch of texts. Splits into chunks of `BATCH_SIZE` and concatenates
 * the per-batch results in input order. Empty input → empty array (no HTTP
 * call). Each text inside the batch must be non-empty.
 */
export async function embedMany(texts: string[]): Promise<Float32Array[]> {
  if (texts.length === 0) return [];

  // Validate up-front: a single empty string would 400 the entire batch.
  for (let i = 0; i < texts.length; i++) {
    const t = texts[i];
    if (typeof t !== 'string' || t.trim() === '') {
      throw new Error(`embedMany: input[${i}] must be a non-empty string`);
    }
  }

  const out: Float32Array[] = [];
  for (let start = 0; start < texts.length; start += BATCH_SIZE) {
    const batch = texts.slice(start, start + BATCH_SIZE);
    const numberLists = await createWithRetry(batch);
    for (const list of numberLists) {
      if (list.length !== EMBEDDING_DIM) {
        throw new Error(
          `embedMany: expected ${EMBEDDING_DIM}-dim vector, got ${list.length}`,
        );
      }
      out.push(Float32Array.from(list));
    }
  }
  return out;
}
