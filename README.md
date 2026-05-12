# Construction Estimating Agent

Grounded Q&A over civil-engineering bid tabulations (CSV) and plan-set PDFs.
Built to the Edgevanta take-home brief — Vercel AI SDK, OpenAI embeddings,
hybrid keyword + vector retrieval, three-method outlier detection, and a
structured `AgentAnswer` schema with explicit confidence and caveats.

---

## Quickstart (< 5 minutes)

```bash
# 1. Clone, install
git clone <this-repo>
cd project-embed-deep
npm install

# 2. Configure
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-...

# 3. Run
npm start -- \
  --csv path/to/sample_bid_tabulation.csv \
  --pdf path/to/plans.pdf \
  --max-pdf-pages 5
```

`--max-pdf-pages` is optional — useful for the 63-page sample plan set —
caps the number of pages parsed end-to-end so the REPL starts faster.
Drop it for a real run.

### REPL session

Once the agent is ready, type questions (the `ask` prefix is optional):

```
> What are the top 5 most expensive bid items?
> Are there any items with unit prices that deviate significantly from the average?
> What does the plan set say about drainage requirements?
> Summarize the key quantities from the bid data.
```

Type `help` for the full command list, `exit`/`quit` or Ctrl-D to leave.

Every answer is rendered with:
- the natural-language answer
- a `[confidence: high|medium|low | grounded: true|false]` summary line
- a `Caveats:` block when `data_caveats` is non-empty
- a `Sources:` numbered list when the answer cites chunks

Tool calls are streamed live above the answer (`→ calling analyzeBidItems({operation: "outlier_detection"})`) so reviewers see the agent reason.

---

## Architecture

```
                ┌────────────┐    ┌────────────┐
                │  CSV file  │    │  PDF file  │
                └─────┬──────┘    └─────┬──────┘
                      │                 │
                      ▼                 ▼
              ┌──────────────┐   ┌──────────────────┐
              │ ingestCsv    │   │ ingestPdf        │
              │ parse rows   │   │ pdfjs text-layer │
              │ +Zod schema  │   │ -> tesseract OCR │
              │ -> 1 chunk   │   │    fallback      │
              │   per item   │   │ -> 1 chunk/page  │
              │   group      │   │                  │
              └──────┬───────┘   └────────┬─────────┘
                     │                    │
            ┌────────┘                    └────────┐
            ▼                                       ▼
    ┌───────────────┐                       ┌───────────────┐
    │ detectOutliers│                       │ qualityScore  │
    │ IQR + MAD +   │                       │ from OCR conf │
    │ ratio_to_min  │                       │ (warn < 0.6)  │
    └──────┬────────┘                       └──────┬────────┘
           │                                       │
           └───────────────────┬───────────────────┘
                               ▼
                ┌────────────────────────────┐
                │ OpenAI text-embedding-3-   │
                │ small (1536 dims)          │
                └────────────┬───────────────┘
                             ▼
                ┌────────────────────────────┐
                │ In-memory cosine store     │
                │ + wink BM25 keyword index  │
                │ (one collection each for   │
                │  csv groups & pdf pages)   │
                └────────────┬───────────────┘
                             ▼
                ┌────────────────────────────┐
                │ hybridSearch — RRF fusion  │
                │ (k = 60), quality filter   │
                └────────────┬───────────────┘
                             ▼
                ┌────────────────────────────┐
                │ Agent tools (Vercel AI):   │
                │  - searchDocuments         │
                │  - analyzeBidItems         │
                │  - queryPlanSet            │
                └────────────┬───────────────┘
                             ▼
                ┌────────────────────────────┐
                │ gpt-4o via generateText    │
                │ stopWhen=stepCountIs(10)   │
                │ system prompt enforces the │
                │ 5 brief rules + JSON shape │
                └────────────┬───────────────┘
                             ▼
                ┌────────────────────────────┐
                │ AgentAnswer (Zod-validated)│
                │  answer, confidence,       │
                │  grounded_in_context,      │
                │  data_caveats[], sources[] │
                └────────────────────────────┘
```

About 15 source files; each has one job. See `IMPLEMENTATION_PLAN.md` §3
for the full directory map and `SPEC_COMPLIANCE.md` for a requirement-by-
requirement traceability matrix.

---

## Key decisions

These are the consequential choices and the reasoning behind each.

### Vercel AI SDK over `@openai/agents`
Right-sized for one agent with a small tool surface; provider-agnostic so
the reasoning model is swappable (drop in `@ai-sdk/anthropic` or any other
provider package without touching agent code). The SDK's `stepCountIs(10)`
is the iteration cap; the loop also halts naturally when the model stops
emitting tool calls.

### In-memory cosine store (not ChromaDB)
The brief calls for "ChromaDB (in-memory, via `chromadb` npm package)" but
the JavaScript `chromadb@3.x` client is a thin REST wrapper over a separate
Chroma server — there is no embedded / in-process backend. Verified in
`node_modules/chromadb/dist/chromadb.d.ts`: `ChromaClientArgs` only accepts
`host` / `port` / `ssl` / `tenant` / `database` (plus a deprecated `path`).
Running a Chroma server would require either a second terminal on every
fresh clone, or a spawn-and-manage subprocess that complicates parallel
tests with port collisions.

We therefore implement an in-memory cosine store (`src/store/chroma.ts`)
whose public API mirrors Chroma's exactly — `getOrCreateCollection` /
`upsert` / `query`. The implementation is one file of straightforward
Float32Array math; cosine over a few hundred 1536-dim vectors is on the
order of microseconds. Swapping back to a real Chroma server is a
three-function-body change in that one file; nothing else depends on
the storage layer's internals.

`chromadb` remains in `package.json` as documentation of the intended
future-state target.

### Hybrid BM25 + dense retrieval with Reciprocal Rank Fusion (k=60)
Vector search alone misses exact ID lookups (asking for "item 4040350" is
literal-match shaped, not semantic). BM25 alone misses paraphrased queries.
RRF combines the two ranked lists with `score(d) = Σ 1/(60 + rank_in_list(d))`,
which is rank-only — the BM25-vs-cosine scale mismatch never enters the
math. `k=60` is the Cormack et al. (2009) default that every modern hybrid
retriever uses.

We pull 4× the requested `topK` from each list before fusing, then filter
after fusion by `metadata.qualityScore` so the rank input to RRF isn't
corrupted by quality-based exclusions.

### Three-method outlier detection (IQR + MAD + ratio-to-min)
- **IQR** (n ≥ 3): robust on larger groups, right-skewed distributions.
- **MAD**: `|price - median| / MAD > 2.5`. Robust for small samples
  (2–3 bidders) where IQR would over-flag. Skipped when MAD = 0
  (degenerate distributions where ≥50% of bids equal the median).
- **Ratio-to-min**: `price / min > 3`. Domain-readable — "X× the lowest
  bid" is what an estimator would say in plain English — and assumes no
  particular distribution.

Flags from the three detectors are OR-merged. Each `OutlierFlag` carries a
`methods` array recording which detectors fired, so the agent can cite
them in its answer ("flagged by IQR and ratio-to-min" — the brief's
reference phrasing).

The internal token is `ratio_to_min` (snake_case, matches the brief's
TypeScript union); the `analyzeBidItems` tool exposes a `methods_display`
field with the hyphenated form (`ratio-to-min`) for human-readable output,
and `methods_raw` for downstream code that needs the raw token.

### Quality scoring + caveats propagate from ingest to answer
Every chunk carries a `qualityScore` in `[0, 1]`. CSV rows lose quality
on numeric-coerce failures; PDF pages start at `1.0` for text-layer
extraction and drop to OCR confidence / 100 for OCR pages. The
`hybridSearch` quality filter (default 0.6) drops below-threshold chunks
after RRF. The agent's system prompt rule 3 forces it to surface caveats
whenever quality is low, data is zero, or chunks are missing.

### `ENG_EST_UNIT_PR = 0` in every sample row
Verified across the provided sample `sample_bid_tabulation.csv`. The ingest layer
attaches `"Engineer estimate unavailable"` as a row-level caveat; the
agent (rule 3) is required to surface that caveat in `data_caveats`
whenever it answers from those rows.

### Sample CSV is HEADERLESS with 10 columns
The provided sample `sample_bid_tabulation.csv` has NO header row and only 10
columns (the brief's BidRowSchema specifies 13). The CSV ingestor
(`src/ingest/csv.ts`) detects headerless input and synthesizes the missing
fields:
- `PROJ_ID` is synthesized from the filename (basename, minus extension).
- `ITEM_NO` is synthesized from a hash of `ITEM_DESC` so that distinct
  items map to distinct group keys without colliding.
- Three caveats are attached to every synthesized row, marking the
  synthesis so the agent never claims headered values it doesn't have.

The synthesis is deterministic and re-runs identically on every ingest.

### PDF tiered fallback
- `pdfjs-dist` text layer first (`qualityScore = 1.0`).
- If extracted text < 50 chars, fall back to `tesseract.js` OCR
  (`qualityScore = data.confidence / 100`).
- Pages with `qualityScore < 0.6` are tagged `low_confidence: true` in
  metadata and carry a warning, but **are not discarded** — the brief is
  explicit that messy data must survive, not be silently dropped.

A shared tesseract worker is initialised once and torn down on shutdown.

---

## What I'd change with more time

- **Persistent vector store (`pgvector`)** — current in-memory store is
  per-process; ingestion runs from scratch on every start. A persistent
  store (and a re-ingest-only-on-change flag) would let the REPL launch
  instantly on subsequent runs.
- **Cross-encoder reranking** — current retrieval is a single-pass hybrid
  RRF. A cross-encoder (e.g. `bge-reranker-base`) on the top-30 RRF hits
  would noticeably improve precision at top-5.
- **Vision-model PDF extraction** — for pages with complex tables and
  drawings (plan-set sheets), a vision model (`gpt-4o` itself, or a
  dedicated layout model) extracts table structure that tesseract flattens
  into unstructured text.
- **Cross-project outlier comparison** — same `ITEM_NO` across multiple
  `PROJ_ID` values. Useful for an estimator asking "is this bid in line
  with historical pricing for asphalt across our portfolio?"
- **Multi-project item-description normalization** — "ASPHALT SURFACE
  COURSE TYPE D" vs "ASPH SURF CRSE TYPE D" should fold to one canonical
  item for cross-project comparison.
- **Per-cell PDF table confidence** — currently we score a whole OCR
  page; in practice the header cells of a bid-tabulation table are
  high-confidence and only the small numeric cells degrade.
- **File upload UI** — current CLI accepts one CSV + one PDF; a tiny
  upload UI (drag-drop) with per-file progress would make the demo more
  appealing without changing the core pipeline.
- **Streaming agent responses** — `generateText` is used; `streamText`
  with token-by-token rendering in the REPL would feel more responsive,
  especially on the 4-step example questions.

---

## Known quirks

- **`Warning: TT: undefined function: 32`** — pdfjs may print this warning
  to stderr on some PDFs while parsing certain TrueType glyph tables. It
  is harmless; pdfjs continues to extract text correctly. No action
  required; we do not suppress it because suppression would hide other
  pdfjs warnings that ARE worth seeing.

---

## Tests

```bash
npm test                 # vitest — all 36 tests
npm test outliers        # detectOutliers only
npm test retrieval       # hybrid retrieval only
npm test tools           # three agent tools
npm test agent           # askAgent loop (mocked LLM)
npm test e2e             # end-to-end deviation question
```

Coverage:

| File | Tests | Proves |
|---|---|---|
| `tests/outliers.test.ts` | 8 | All three detectors fire on known cases; `methods` populated; empty/uniform groups return `[]`; `detail` string includes price/mean/min/methods. |
| `tests/retrieval.test.ts` | 6 | `minQualityScore` filter; RRF math (chunk that ranks #1 in both lists strictly beats one ranked #1 in only one); pre-built BM25 index; empty store / query short-circuit. |
| `tests/tools.test.ts` | 16 | Each of the three tools — search respects `minQualityScore` and merges `source='both'`; analyze covers all four operations with filter + `n` correctness; queryPlanSet enforces 0.85 floor when `requireHighConfidence` is true. Hyphenated `ratio-to-min` display verified. |
| `tests/agent.test.ts` | 5 | Happy path, ```json``` fence tolerance, retry on invalid JSON, retry on schema-mismatch valid JSON, fallback skeleton when both passes fail. |
| `tests/e2e.test.ts` | 1 | Spec-mandated proof: deviation question, multi-bidder fixture with detected outlier, asserts bidder name + `$400` + `ratio-to-min` in the answer text, `confidence: 'high'`, non-empty sources, non-empty caveats, `analyzeBidItems` in the tool-call trace. |

All tests are hermetic — `embed`/`embedMany` are mocked at module scope
and `generateText` is mocked via the public `generateTextFn` injection
point on `askAgent`. No OpenAI calls fire during the suite. Full suite
runs in under 250 ms on a 2025 laptop.

---

## Project files

- `IMPLEMENTATION_PLAN.md` — 10-step build plan with checkpoints, decision
  matrices, and the brief's defect inventory.
- `SPEC_COMPLIANCE.md` — traceability matrix mapping every brief and spec
  requirement to source files and tests.

---

## Build

```bash
npm run build      # tsc (strict, NodeNext, ES2022) — zero errors expected
npm run dev        # tsx watch (auto-reload on file change)
```

Compiled output lives in `dist/` (gitignored). `npm start` uses `tsx`
directly so no build step is required for normal operation.
