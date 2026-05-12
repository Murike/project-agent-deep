# Spec Compliance — Traceability Matrix

**Source spec:** `Take Home Test Spec.docx.pdf` (Edgevanta, 2026-04-12)
**Implementation plan:** `IMPLEMENTATION_PLAN.md` (this directory)

This document audits the implementation plan against the take-home spec. Each requirement, evaluation criterion, and explicit non-goal is mapped to where the plan addresses it. **If a row is not green, the plan is wrong — not this document.**

---

## 1. Explicit Requirements

| Spec requirement | Plan section | Status |
|---|---|---|
| Accepts file uploads (CSV and PDF) | §3 (CLI args), §4 step 9 (CLI) | ✓ |
| Parses and stores the content | §4 step 3 (CSV), §4 step 5 (PDF) | ✓ |
| Generates embeddings for semantic search | §4 step 6 (`text-embedding-3-small`) | ✓ |
| Answers natural language questions | §4 step 8 (agent loop), §4 step 9 (REPL) | ✓ |
| OpenAI SDK for embeddings | §2 (`openai` package), §4 step 6 | ✓ |
| Any LLM provider for reasoning | §2 — `gpt-4o` via Vercel AI SDK (OpenAI + Anthropic both installed) | ✓ |
| Any vector store | §2, §4 step 6 — ChromaDB | ✓ |
| Runnable locally, README clone-to-working in < 5 min | §7 README outline, §4 step 10 checkpoint, §9 checklist | ✓ |

---

## 2. Sample Questions Coverage

The spec says these are *examples, not exhaustive* — the agent must handle reasonable follow-ups. The plan covers each with a routed tool:

| Question | Routed to | Plan section |
|---|---|---|
| "What are the top 5 most expensive bid items?" | `analyzeBidItems({ operation: 'top_n_by_price', n: 5 })` | §4 step 7, §5 |
| "Are there any items with unit prices that deviate significantly from the average?" | `analyzeBidItems({ operation: 'outlier_detection' })` → returns pre-computed `OutlierFlag[]` with `methods` array | §4 step 4, §4 step 7, §5 |
| "What does the plan set say about drainage requirements?" | `queryPlanSet({ topic: 'drainage', requireHighConfidence: false })` → hybrid PDF retrieval with citations | §4 step 7, §5 |
| "Summarize the key quantities from the bid data" | `analyzeBidItems({ operation: 'summarize' })` | §4 step 7, §5 |
| Follow-up natural-language queries | `searchDocuments({ query, source: 'both' })` falls back when no analytic tool fits | §4 step 7, §5 |

---

## 3. Evaluation Criteria

The spec calls out five evaluation axes. The plan addresses each as the primary design driver of one or more sections.

### 3.1 Architecture decisions

> *"How you structure the system — file parsing, chunking strategy, embedding storage, retrieval, and response generation. We care about why you made your choices."*

| Decision | Plan reference | Rationale |
|---|---|---|
| File parsing | §4 steps 3 (CSV) and 5 (PDF) | Zod `.passthrough()` for forward compat; tiered PDF (text layer → OCR) |
| Chunking | §4 step 3 (CSV: per `PROJ_ID+ITEM_NO` group), §4 step 5 (PDF: per page) | Group-level granularity matches bid analytical queries |
| Embedding storage | §4 step 6 (ChromaDB, two collections) | Separate `csv` and `pdf` collections enable source-scoped retrieval |
| Retrieval | §5 (`store/retrieval.ts`, RRF k=60) | Hybrid BM25 + dense covers exact-ID lookups that vectors miss |
| Response generation | §4 step 8 (`AgentAnswerSchema` enforced) | Schema-validated answers carry confidence + caveats + sources |
| README "Key decisions" | §7 | Documents the *why* per spec |

### 3.2 Data handling

> *"How you deal with messy inputs — CSV columns you've never seen, PDF pages that don't OCR cleanly, missing data, inconsistent formats."*

| Mess | How handled | Plan reference |
|---|---|---|
| CSV columns you've never seen | `BidRowSchema.passthrough()` keeps unknown columns intact | §4 step 2, §4 step 3 |
| PDF pages that don't OCR cleanly | OCR confidence → `qualityScore`; `< 0.6` → `low_confidence: true`; *not discarded* | §4 step 5, §8.4 |
| Missing data (numeric coerce fail) | Caveat appended; row preserved with reduced `qualityScore`; never dropped | §4 step 3 |
| `ENG_EST_UNIT_PR = 0` for every sample row | Caveat `"Engineer estimate unavailable"`; surfaced in answers | §4 step 3, §8.3 |
| Inconsistent numeric formats (`$`, `,`) | Pre-clean before Zod coercion | §5 (`src/ingest/csv.ts`) |

### 3.3 Query quality

> *"Whether the agent returns accurate, grounded answers — and whether it knows when it doesn't have enough information."*

| Lever | Plan reference |
|---|---|
| `AgentAnswerSchema` requires `grounded_in_context` and `confidence` on every answer | §4 step 2, §4 step 8 |
| System prompt rule: "If evidence is insufficient, set `confidence: 'low'` and `grounded_in_context: false` — do not guess" | §4 step 8 |
| System prompt rule: "Always use tools — never answer from training knowledge for project-specific facts" | §4 step 8 |
| Schema-parse-or-retry guarantees no malformed answers reach the user | §4 step 8, §5 (`agent.ts`) |
| Tool results return citations (`sources[]`) | §4 step 2 (schema), §4 step 7 |

### 3.4 Deviation detection (spec calls this out explicitly)

> *"Can the agent identify outliers in the bid data? If a unit price is 10x the average for similar items, does the system surface that?"*

| Lever | Plan reference |
|---|---|
| **Three-method detector** (IQR + MAD + ratio-to-min) — each method catches different edge cases | §4 step 4, §5 (`outliers.ts`) |
| Ratio-to-min flags `price/min > 3` — directly handles the spec's "10× the average" scenario | §5, §8.2 |
| Run **at ingest time** — outliers stored in chunk metadata so retrieval is instant | §4 step 4 |
| `OutlierFlag.methods` array surfaced in the agent's answer ("flagged by IQR and ratio-to-min") | §4 step 8 |
| Test verifies the flag includes bidder + price + methods | §4 step 4, §6, §9 checklist |

### 3.5 Code quality

> *"Readable, well-structured code. Tests where they matter. No over-engineering."*

| Lever | Plan reference |
|---|---|
| ~15 files, each with a single responsibility | §3 |
| 4 test files, focused on logic that's hard to verify by running the app | §6 |
| `outliers.ts` is pure — easy to test and reason about | §5 |
| No premature abstraction (e.g., no provider abstraction beyond Vercel AI SDK's built-in) | §2 |
| Strict TypeScript; Zod at boundaries | §4 step 1 (tsconfig), §4 step 2 (Zod) |
| Cuts ordered for time-pressure scenarios | §10 |

---

## 4. "Good vs Great" — Tool-Use Tier

> *"A great submission builds an interface that an LLM can operate — where the agent's capabilities are exposed as structured tools that another system could call programmatically. Think: tool-use patterns, structured inputs/outputs, composable operations."*

| Trait | Plan reference |
|---|---|
| Capabilities exposed as structured tools | §4 step 7 — three `tool()` definitions with Zod params |
| Structured inputs (Zod schemas) | §4 step 2, §4 step 7 |
| Structured outputs (each tool returns plain JSON; final answer parsed with `AgentAnswerSchema`) | §4 step 8 |
| Composable operations | `analyzeBidItems` exposes 4 operations under one tool; agent composes calls across all three tools in one ReAct loop | §4 step 7, §4 step 8 |
| Another system could invoke programmatically | Tools and the agent function are exported; the CLI is one of many possible front-ends | §3 (separate `cli/` and `agent/` modules) |

---

## 5. Non-Goals — Things Deliberately Not Built

The spec explicitly lists what is *not* evaluated. The plan respects these:

| Non-goal (spec) | Plan handling |
|---|---|
| UI polish | CLI/REPL only — no web UI |
| Deployment | Local only, single-machine |
| Perfect OCR | `qualityScore` propagates imperfection; tiered fallback handles messiness without pretending it's clean |

§8.6 of the plan lists these explicitly so reviewers see the discipline.

---

## 6. Submission Requirements

| Spec requirement | Plan reference |
|---|---|
| Push to a GitHub repo | (user-driven — outside the plan's scope; no auto-commit) |
| README: How to run it | §7 — quickstart with five steps |
| README: Key decisions and why | §7 — six decisions documented |
| README: What you'd change with more time | §7 — five items listed |

---

## 7. Time Budget

> *"Expect ~3-4 hours of focused work."*

The plan's §10 totals 4h35m end-to-end with all extras. Mandatory work (Steps 1–9) fits inside 4 hours. Steps 4 (outliers + tests), 6 (retrieval), and 7 (tools) are the largest blocks because they map to the most-weighted evaluation criteria (deviation detection, query quality, tool-use tier).

---

## 8. Open Risks Tracked

| Risk | Where flagged | Mitigation |
|---|---|---|
| ChromaDB JS client requires a server | §8.1 — decision matrix | Two fallbacks documented |
| Brief's outlier snippet has a `minPrice` typo | §8.2 | Fix called out; corrected in implementation |
| Sample CSV's engineer-estimate column is uniformly zero | §8.3 | Treated as missing; surfaced as caveat |
| Agent infinite tool loop | §8.5 | `maxSteps: 10` cap |
| Time overrun | §10 | Cut order specified |

---

## Conclusion

Every requirement, evaluation criterion, and non-goal in `Take Home Test Spec.docx.pdf` is addressed in `IMPLEMENTATION_PLAN.md`. The plan is faithful to the brief's stack and prescriptions, with the one brief-level defect (the `minPrice` typo) corrected during implementation per §8.2.

The plan optimizes for the spec's highest-weight evaluation axes — **architecture decisions, deviation detection, and tool-use interface** — in that order, while keeping the build inside the 3–4 hour budget the spec calls out.
