# Implementation Plan — Construction Estimating Agent

**Target directory:** `/home/richter/Projects/Independent/project-embed-deep`
**Source brief:** `Construction Estimating Agent — LLM Implementation Brief.md` (Edgevanta)
**Source spec:** `Take Home Test Spec.docx.pdf` (Edgevanta)
**Companion doc:** `SPEC_COMPLIANCE.md` (in this directory) — traceability matrix
**Sample data:** `Edgevanta/project-1-bid-data/` — `sample_bid_tabulation.csv` + `plans.pdf` + 2 spec PDFs
**Estimated effort:** ~3–4 hours of focused work (matches spec)

The brief states *"All decisions are resolved. Follow this as written."* This plan turns the brief into an ordered, checkpointed build path. Where the brief is ambiguous or contains a defect, that is flagged in §8.

---

## 1. Goals (spec priority order)

1. **Architecture decisions** — clear module boundaries; defensible choices documented in README.
2. **Data handling** — messy CSV columns and messy OCR handled without dropping data.
3. **Query quality** — grounded answers with confidence + caveats; refuses when evidence is thin.
4. **Deviation detection** — outliers surfaced automatically (IQR + MAD + ratio-to-min).
5. **Code quality** — readable, tested where it matters, no over-engineering.
6. **Tool-use interface** — three structured tools the LLM operates (the "great" tier in the spec).

### Non-goals (per spec)

- UI polish — CLI is sufficient.
- Deployment — local only.
- Perfect OCR — handling messiness matters more than extraction perfection.

### Hard constraints

- Clone → working in **< 5 minutes** (spec).
- OpenAI SDK for embeddings (`text-embedding-3-small`) — mandatory.
- TypeScript end-to-end.
- README documents how-to-run, key decisions, and what-with-more-time.

---

## 2. Tech Stack (from brief — do not deviate)

| Layer | Technology | Package |
|---|---|---|
| Language | TypeScript 5.x (strict) | — |
| Runtime | Node ≥ 20 | — |
| Agent / tool loop | Vercel AI SDK | `ai`, `@ai-sdk/openai`, `@ai-sdk/anthropic` |
| Reasoning LLM | `gpt-4o` (via Vercel AI SDK) | — |
| Embeddings | OpenAI SDK, `text-embedding-3-small` (1536 dims) | `openai` |
| Schema validation | Zod | `zod` |
| CSV parsing | papaparse | `papaparse` |
| PDF text extraction | pdfjs-dist (text layer) | `pdfjs-dist` |
| OCR fallback | tesseract.js | `tesseract.js` |
| Vector store | ChromaDB (local) | `chromadb` |
| Keyword search | BM25 | `wink-bm25-text-search` |
| TS execution | tsx (dev) + tsc (build) | `tsx`, `typescript` |
| Test runner | vitest | `vitest` |

Both `@ai-sdk/openai` and `@ai-sdk/anthropic` are installed (per the brief) so the reasoning provider can be swapped without code edits. `gpt-4o` is the default.

> **ChromaDB JS note.** The brief calls for "ChromaDB (in-memory, via `chromadb` npm package)." The JS client currently expects a running Chroma server. Two acceptable resolutions:
>
> 1. Run `chromadb` server locally on first `npm start` (subprocess) and connect to `http://localhost:8000`.
> 2. Use the persistent-client + a local data directory.
>
> Either is fine — see §8.1 for the decision matrix. Pick option 1 if it boots cleanly in <5 min on a fresh clone (matches spec); otherwise option 2.

---

## 3. Directory Layout

```
project-embed-deep/
├── package.json
├── tsconfig.json                       # strict, NodeNext, ES2022
├── .env.example                        # OPENAI_API_KEY=...
├── .gitignore                          # data/, .env, node_modules, dist
├── README.md
├── IMPLEMENTATION_PLAN.md              # this file
├── SPEC_COMPLIANCE.md                  # traceability matrix
├── data/                               # gitignored — chroma data, page cache
└── src/
    ├── index.ts                        # CLI entry — `ingest <csv> <pdf>` then REPL
    ├── config.ts                       # env, model names, thresholds
    ├── types.ts                        # Zod schemas + TS types
    ├── ingest/
    │   ├── csv.ts                      # papaparse + BidRowSchema.passthrough()
    │   ├── csv-grouping.ts             # group by PROJ_ID + ITEM_NO; build summary text
    │   ├── pdf.ts                      # per-page: pdfjs → tesseract fallback
    │   ├── outliers.ts                 # IQR + MAD + ratio-to-min (per item group)
    │   └── pipeline.ts                 # orchestrator: parse → outliers → embed → store
    ├── store/
    │   ├── chroma.ts                   # Chroma client, two collections (csv, pdf)
    │   ├── bm25.ts                     # in-memory BM25 over chunk texts
    │   └── retrieval.ts                # hybrid search + RRF + quality filter
    ├── embeddings.ts                   # batched OpenAI embedding calls
    ├── agent/
    │   ├── tools.ts                    # searchDocuments | analyzeBidItems | queryPlanSet
    │   ├── system-prompt.ts            # system prompt text
    │   └── agent.ts                    # generateText({ maxSteps: 10, ... }) wrapper
    └── cli/
        └── repl.ts                     # readline loop: prompt → ask → render answer
└── tests/
    ├── outliers.test.ts                # three-method detection
    ├── retrieval.test.ts               # hybrid retrieval + minQualityScore filter
    ├── tools.test.ts                   # one test per tool
    └── e2e.test.ts                     # deviation question end-to-end (mocked LLM)
```

**~15 source files.** Each has one job. Tests focus on logic that's hard to verify by running the app.

---

## 4. Build Order — 10 ordered steps

Each step ends with a checkpoint. If a step takes >50% over budget, ship a degraded version and document the cut in the README (per spec: "what you'd change with more time").

### Step 1 — Bootstrap (15 min)

- `npm init -y`. Install runtime deps: `ai @ai-sdk/openai @ai-sdk/anthropic openai zod papaparse pdfjs-dist tesseract.js chromadb wink-bm25-text-search`.
- Install dev deps: `typescript tsx vitest @types/node @types/papaparse`.
- Write `tsconfig.json` (strict, NodeNext, ES2022).
- Write `.env.example` (`OPENAI_API_KEY=`) and `.gitignore`.
- Add `package.json` scripts: `dev` (tsx watch), `start`, `build` (tsc), `test` (vitest).
- **Checkpoint:** `npm run dev` prints "agent ready" and exits cleanly.

### Step 2 — Zod schemas and types (15 min)

- `src/types.ts`:
  - `BidRowSchema` with `.passthrough()` (brief §CSV Ingestion).
  - `OutlierFlag` interface (brief §Outlier Detection).
  - `PageExtraction` type (brief §PDF Ingestion).
  - `AgentAnswerSchema` (brief §Agent Answer Schema).
  - `Chunk` type carrying `{ id, document, embedding, metadata }`.
- **Checkpoint:** `tsc --noEmit` is clean.

### Step 3 — CSV ingestion + per-row quality flags (25 min)

- `src/ingest/csv.ts`: papaparse → Zod parse each row.
  - On numeric coerce failure, push caveat + reduce `qualityScore`.
  - On `ENG_EST_UNIT_PR === 0`, add caveat `"Engineer estimate unavailable"`.
  - **Do not drop rows** — store with reduced quality.
- `src/ingest/csv-grouping.ts`: group by `PROJ_ID + ITEM_NO`; render the natural-language summary text exactly as shown in brief §CSV Ingestion (item, project, bidders + prices, rank-1 bidder, EXT_AMT range).
- **Checkpoint:** Calling `ingestCsv(sample_bid_tabulation.csv)` produces N groups with summaries and per-row caveats logged.

### Step 4 — Outlier detection + tests (40 min)

- `src/ingest/outliers.ts`: implement `detectOutliers(bids)` from the brief verbatim, **with one fix** (see §8.2): `const minPrice = prices[0]` (not `const minPrice = prices`). The brief's snippet assigns the array; index 0 is the intent because `prices` is pre-sorted.
- Run at ingest time, per group; attach `outliers: OutlierFlag[]` to chunk metadata.
- `tests/outliers.test.ts`:
  - 2 bids, one 4× the other → MAD + ratio-to-min flag the high bid.
  - 5 bids with one obvious outlier → all three methods flag it.
  - Uniform group → empty array.
  - The `methods` array on each flag is populated.
- **Checkpoint:** `npm test outliers` green.

### Step 5 — PDF ingestion with tiered fallback (35 min)

- `src/ingest/pdf.ts`:
  - For each page: `pdfjs-dist` text layer.
  - If extracted text < 50 chars, render page → `tesseract.js`.
  - Tag each page: `{ method: 'text_layer' | 'ocr', qualityScore: confidence/100, warnings: [...] }`.
  - `qualityScore < 0.6` → mark `low_confidence: true`. **Do not discard.**
- One chunk per page; embed the extracted text; metadata carries page-level extraction info.
- **Checkpoint:** `ingestPdf(plans.pdf)` returns N page chunks; at least one is `method: 'ocr'` for the scanned plan set sample.

### Step 6 — Embeddings + ChromaDB + BM25 + hybrid retrieval (40 min)

- `src/embeddings.ts`: batched OpenAI `text-embedding-3-small` calls (batch size 64). Retry on 429 with exponential backoff.
- `src/store/chroma.ts`:
  - Init two collections: `"csv"` and `"pdf"`.
  - `upsert(id, document, embedding, metadata)`.
  - `query(queryEmbedding, k, where)`.
- `src/store/bm25.ts`: build an in-memory BM25 index per collection over the embedded `document` text.
- `src/store/retrieval.ts`:
  - `hybridSearch({ query, collection, topK, minQualityScore })`:
    1. BM25 search → ranked IDs.
    2. Embed query → Chroma vector search → ranked IDs.
    3. Merge with **Reciprocal Rank Fusion** (k=60).
    4. Drop results where `metadata.qualityScore < minQualityScore`.
- `tests/retrieval.test.ts`: with two seeded chunks (one high-quality, one low), `minQualityScore: 0.7` excludes the low one.
- **Checkpoint:** Tests green; manual smoke: query `"asphalt"` returns the asphalt item group from the sample CSV.

### Step 7 — Agent tools (40 min)

Three tools using the Vercel AI SDK `tool()` helper with Zod params (brief §Agent Tools).

- `searchDocuments({ query, source: 'csv' | 'pdf' | 'both', topK, minQualityScore })`:
  - Hybrid retrieval; returns chunks with metadata.
- `analyzeBidItems({ operation, filter?, n? })`:
  - `top_n_by_price` — sort chunks by `EXT_AMT` or `UNIT_PR`; return top N.
  - `outlier_detection` — return pre-computed `OutlierFlag[]` from chunk metadata (including `methods` array).
  - `summarize` — aggregate quantities and totals across groups.
  - `compare_bidders` — group by `BIDDER` across items.
  - **Pure computation, no LLM.**
- `queryPlanSet({ topic, requireHighConfidence })`:
  - Calls `hybridSearch` on the `pdf` collection with `minQualityScore: 0.85` if `requireHighConfidence`, else `0.5`.
- `tests/tools.test.ts`: one test per tool — search returns chunks and respects `minQualityScore`; analyze returns flags with non-empty `methods`; queryPlanSet excludes low-confidence pages when high confidence required.
- **Checkpoint:** Each tool callable in isolation; tests green.

### Step 8 — Agent loop + system prompt + answer schema (25 min)

- `src/agent/system-prompt.ts`: system prompt with the five rules from brief §Agent Answer Schema:
  1. Always use tools — never answer from training knowledge for project-specific facts.
  2. For numeric analysis use `analyzeBidItems`, not `searchDocuments`.
  3. Populate `data_caveats` whenever data is zero/missing/low-confidence.
  4. Report outlier `methods` array (e.g., "flagged by IQR and ratio-to-min").
  5. If evidence is thin, set `confidence: 'low'`, `grounded_in_context: false`; don't guess.
- `src/agent/agent.ts`:
  - `generateText({ model: openai('gpt-4o'), maxSteps: 10, system, tools, prompt })`.
  - Wrap in a function that returns a `z.infer<typeof AgentAnswerSchema>` — parse the final text against `AgentAnswerSchema`. If parse fails, retry once with a "your last response did not match the schema" follow-up; otherwise fall back to a `confidence: 'low'` skeleton.
- **Checkpoint:** Manual ask "What are the top 5 most expensive bid items?" returns a valid `AgentAnswer` object.

### Step 9 — CLI + REPL (15 min)

- `src/cli/repl.ts`: readline-based loop. Commands: `ask <question>`, `help`, `exit`. Ingest happens once at startup from CLI args.
- `src/index.ts`: parse args `[--csv path] [--pdf path]`; ingest both; start REPL.
- Stream tool-call traces to stdout (`→ calling analyzeBidItems({operation: "outlier_detection"})`) so reviewers see the agent reason.
- **Checkpoint:** `npm start -- --csv sample_bid_tabulation.csv --pdf plans.pdf` → REPL accepts the four spec example questions and prints answers.

### Step 10 — Tests, README, polish (25 min)

- `tests/e2e.test.ts`: end-to-end with a *real* mocked LLM (or recorded LLM responses) for the deviation question, verifying that the answer text mentions at least one outlier with bidder + price + methods.
- README per §7.
- `npm run build` clean; `npm test` green; `npm start` end-to-end works on a fresh `npm install`.
- **Checkpoint:** Stopwatch a fresh clone → working in <5 min on a clean machine.

---

## 5. Component Details — what each file owns

### `src/types.ts`

- `BidRowSchema` — exact 13 columns from brief, with `.passthrough()` so future unknown columns survive.
- `AgentAnswerSchema` — `answer`, `confidence ('high'|'medium'|'low')`, `grounded_in_context`, `data_caveats[]`, `sources[]`.
- `OutlierFlag` — `bidder`, `unitPr`, `deviation ('high'|'low')`, `methods (('iqr'|'mad'|'ratio_to_min')[])`, `detail`.
- `PageExtraction` — `text`, `method`, `qualityScore`, `warnings[]`.
- `Chunk` — `id`, `document` (the embeddable text), `embedding`, `metadata` (free-form per collection).

### `src/ingest/csv.ts`

Parse with papaparse; iterate; Zod-parse each row; produce `{ row, caveats, qualityScore }`. Pre-clean: trim, strip `$` and `,`. Coerce numerics via `z.coerce.number()`. Caveats are accumulated, never thrown.

### `src/ingest/csv-grouping.ts`

Group by `PROJ_ID + ITEM_NO`. For each group:
- Compute min/max/mean of `UNIT_PR`.
- Render summary text per brief example.
- Compose chunk metadata: `{ projId, itemNo, itemDesc, bids: [...], outliers: OutlierFlag[], qualityScore: avgRowQuality, caveats: [...] }`.

### `src/ingest/outliers.ts`

Implements `detectOutliers(bids)`:
- **IQR** — only when n ≥ 3; flag values outside `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`.
- **MAD** — flag values where `|price − median| / MAD > 2.5`. Robust for small samples.
- **Ratio-to-min** — flag values where `price / min > 3`. Domain-readable; no distribution assumption.
- Merge all three sets; `methods` array records which fired.

Pure function; deterministic; no I/O.

### `src/ingest/pdf.ts`

```typescript
async function extractPage(page) {
  const text = (await page.getTextContent()).items.map(i => i.str).join(' ').trim();
  if (text.length > 50) {
    return { text, method: 'text_layer', qualityScore: 1.0, warnings: [] };
  }
  const { data } = await Tesseract.recognize(await renderPageToImageUrl(page));
  const confidence = data.confidence / 100;
  return {
    text: data.text,
    method: 'ocr',
    qualityScore: confidence,
    warnings: confidence < 0.6 ? ['Low OCR confidence — content may be inaccurate'] : [],
  };
}
```

Shared single Tesseract worker (initialize once, terminate on shutdown).

### `src/store/chroma.ts`

- `ChromaClient({ path: 'http://localhost:8000' })` (option 1) **or** `new ChromaClient({ persistDirectory: './data/chroma' })` (option 2 — see §8.1).
- Two collections: `csv` and `pdf`.
- `upsertChunks`, `queryByEmbedding`, `getById`.

### `src/store/retrieval.ts`

Reciprocal Rank Fusion (k=60):
```
rrf_score(d) = Σ_over_lists  1 / (k + rank_in_list(d))
```

Pseudocode:
```typescript
const bmHits = bm25.search(query, topK * 4);
const vecHits = chroma.query(await embed(query), topK * 4);
const scores = new Map<string, number>();
[bmHits, vecHits].forEach(list =>
  list.forEach((id, i) => scores.set(id, (scores.get(id) ?? 0) + 1 / (60 + i)))
);
const ranked = [...scores.entries()]
  .sort((a, b) => b[1] - a[1])
  .map(([id]) => getChunkById(id))
  .filter(c => (c.metadata.qualityScore ?? 1) >= minQualityScore)
  .slice(0, topK);
```

### `src/agent/tools.ts`

Three tools, each with a Zod `parameters` schema and an `execute` function returning a plain JSON-serializable object. Tool return shapes are documented in the tool description so the LLM knows what to expect.

### `src/agent/agent.ts`

```typescript
const result = await generateText({
  model: openai('gpt-4o'),
  maxSteps: 10,
  system: SYSTEM_PROMPT,
  tools: { searchDocuments, analyzeBidItems, queryPlanSet },
  prompt: userQuery,
});
return AgentAnswerSchema.parse(JSON.parse(result.text));
```

If parsing fails, retry with `"Your previous response was not valid JSON matching AgentAnswerSchema. Return only JSON conforming to the schema."` Cap at one retry.

---

## 6. Testing Plan (per brief §Testing)

| Test | What it proves | Required by brief? |
|---|---|---|
| `outliers.test.ts` | Three-method detector flags known cases; `methods` populated | ✓ |
| `retrieval.test.ts` | Hybrid retrieval works; `minQualityScore` filters | ✓ (searchDocuments) |
| `tools.test.ts` | Each tool's contract holds; `queryPlanSet` filters low-confidence | ✓ (queryPlanSet) |
| `e2e.test.ts` | The deviation question yields an answer with bidder name + price + methods | ✓ |

Goal: <3s suite. No mock-the-mock tests. No coverage for thin wrappers around OpenAI/Chroma — those run as part of E2E.

---

## 7. README Outline (per brief §README + spec §Submission)

```markdown
# Construction Estimating Agent

## Quickstart (< 5 minutes)
1. Clone, `cd project-embed-deep`
2. `npm install`
3. `cp .env.example .env` → add `OPENAI_API_KEY`
4. (If using Chroma server) `npx chromadb run` in a second terminal
5. `npm start -- --csv path/to/bid.csv --pdf path/to/plans.pdf`

In the REPL:
- ask What are the top 5 most expensive bid items?
- ask Are there unit-price outliers?
- ask What does the plan set say about drainage?
- ask Summarize key quantities

## Architecture
[diagram: CLI → ingestion (CSV + PDF) → Chroma + BM25 → tools → agent]

## Key decisions
- Vercel AI SDK over @openai/agents — right-sized for one agent, provider-agnostic
- ChromaDB locally — zero infrastructure for evaluation
- Hybrid BM25 + dense retrieval with RRF — exact item lookups vector-only misses
- Three-method outlier detection (IQR + MAD + ratio-to-min):
  - IQR handles larger groups (4+)
  - MAD handles small samples (2–3 bidders)
  - Ratio-to-min is domain-readable; no distribution assumption
- Quality score on every chunk — uncertainty propagates from ingest to answer
- `ENG_EST_UNIT_PR = 0` in all sample rows — engineer estimates unavailable; surfaced as caveat

## What I'd change with more time
- Persistent vector store (pgvector) — current setup is per-process
- Cross-encoder reranking for higher precision
- Vision-model PDF extraction for pages with complex drawings/tables
- Cross-project outlier comparison (same ITEM_NO across PROJ_IDs)
- Multi-project item-description normalization
```

---

## 8. Risks & Implementation Notes

### 8.1 ChromaDB JS client — embedded vs server

The brief says *"ChromaDB (in-memory, via `chromadb` npm package)"*. The JS client connects to a Chroma server; it does not run Chroma in-process.

**Decision matrix:**

| Option | Pros | Cons | Recommended? |
|---|---|---|---|
| 1. Start Chroma server via `npx chromadb run` in a second terminal | Faithful to brief; standard Chroma setup | Two terminals on first run; spec says <5 min — still meets it | Yes if it boots cleanly on Mac/Linux/Windows |
| 2. Use ChromaClient with `persistDirectory` (single-process) | One command; no second terminal | Less common config; check API support | Fallback |
| 3. Swap to in-memory cosine over `Float32Array` | One file, zero deps beyond `openai` | Deviates from brief | Last resort if both above fail |

README documents whichever is chosen.

### 8.2 Brief defect — `outliers.ts` ratio-to-min snippet

Lines 162–166 of the brief show:

```typescript
const ratioFlagged = new Set<string>();
const minPrice = prices;            // ← bug: assigns the array, not the minimum
if (minPrice > 0) {                  // ← compares array to 0 (always false)
  bids.forEach((b) => {
    if (b.unitPr / minPrice > 3) ratioFlagged.add(b.bidder);
  });
}
```

**Intent (since `prices` is pre-sorted ascending):**
```typescript
const minPrice = prices[0];
if (minPrice > 0) { ... }
```

Implement the corrected version. Mention the fix briefly in a code comment for the reviewer.

### 8.3 Sample CSV characteristics (verify on ingest)

- `ENG_EST_UNIT_PR = 0.0` for every row — treat as missing; surface as a global caveat.
- Multiple bidders per `(PROJ_ID, ITEM_NO)` — the grouping unit is correct.
- Numeric fields may have `$` or `,` — pre-clean before Zod coercion.

### 8.4 OCR confidence floor

`qualityScore` is OCR confidence ÷ 100. The brief sets the threshold at `0.6`. Pages below this go into Chroma anyway with `low_confidence: true`. Default `minQualityScore` for `searchDocuments` is `0.6`; `queryPlanSet` defaults to `0.5` (slightly lower because high-confidence pages aren't always available for plan-set queries).

### 8.5 maxSteps: 10 — agent termination

`maxSteps: 10` is the Vercel AI SDK iteration cap; the loop also terminates when the model emits no further tool calls. If the model loops on a thin question, `maxSteps` halts it; the answer should then have `confidence: 'low'`, `grounded_in_context: false`.

### 8.6 Things to NOT build (spec)

The spec explicitly lists what's not being evaluated. Don't spend time on:
- A web UI.
- A deployment / Docker setup.
- Pixel-perfect OCR — accept imperfection; convey it via `qualityScore`.

### 8.7 Single-file ingest assumption

CLI accepts one CSV and one PDF. Multi-file ingest is a "with more time" item in the README.

---

## 9. Final Checklist (run before submission)

- [ ] `npm install` completes on a fresh clone in <2 min.
- [ ] `.env.example` documents `OPENAI_API_KEY`.
- [ ] All 15 source files from §3 exist; each has one job.
- [ ] All 4 test files pass: `outliers`, `retrieval`, `tools`, `e2e`.
- [ ] `npm run build` (`tsc`) emits zero errors.
- [ ] All four spec example questions return non-empty, schema-valid answers:
  - [ ] "What are the top 5 most expensive bid items?"
  - [ ] "Are there any items with unit prices that deviate significantly from the average?"
  - [ ] "What does the plan set say about drainage requirements?"
  - [ ] "Summarize the key quantities from the bid data."
- [ ] At least one answer surfaces an outlier with bidder + price + `methods` array.
- [ ] At least one answer cites a PDF page number.
- [ ] At least one answer carries a non-empty `data_caveats` (engineer-estimate-unavailable, or low-confidence OCR).
- [ ] README quickstart verified end-to-end on a fresh clone.
- [ ] `SPEC_COMPLIANCE.md` reviewed; every requirement has a green check.
- [ ] No `git commit` / `git push` from the AI — the user pushes manually (per workflow preference).

---

## 10. Time Budget (matches spec's 3–4 hour target)

| Phase | Cumulative |
|---|---|
| Steps 1–2 (bootstrap, types) | 0:30 |
| Steps 3–4 (CSV + outliers + tests) | 1:35 |
| Step 5 (PDF) | 2:10 |
| Step 6 (embeddings + Chroma + BM25 + RRF) | 2:50 |
| Step 7 (tools) | 3:30 |
| Steps 8–10 (agent, CLI, tests, README) | 4:35 |

If running short on time after Step 7, cut in this order: (1) BM25 + RRF — fall back to vector-only retrieval. (2) `summarize` + `compare_bidders` operations in `analyzeBidItems`. (3) E2E test (keep the three unit tests). Document any cuts in the README's "what you'd change with more time."
