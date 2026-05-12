# Refactoring — Required Adjustments

Tracking required adjustments to the project. Each item describes the change, its motivation, and notes on scope.

---

## 1. Ingest files via natural prompt — multi-file and directory input

**Current behavior.** Ingestion is driven by CLI flags consumed once at startup (`src/index.ts`): exactly one `--csv` and/or one `--pdf`, with an optional `--max-pdf-pages` cap. After ingest the REPL takes over and the store is read-only for the rest of the session.

**Required adjustment.** Move ingestion behind a natural-language prompt in the REPL so the user can say things like:

- `ingest bid-1.csv and bid-2.csv`
- `ingest the plans folder`
- `also ingest ./more-data/plans-addendum.pdf`

Two new capabilities fall out of this:

1. **Multiple files mentioned at once.** The handler must accept N paths in one prompt, dispatch each to the appropriate leg (CSV → `ingestCsv`, PDF → `ingestPdf`) based on extension, and report per-file results (or per-file errors without aborting the rest).
2. **Whole directory.** When the path resolves to a directory, recursively enumerate `.csv` and `.pdf` files (configurable depth; ignore hidden dirs / `node_modules`) and ingest each. Surface a summary of what was picked up and what was skipped.

**Implementation notes.**

- Parse paths out of the natural prompt — quoted paths, comma- or "and"-separated lists, and bare tokens that resolve to existing filesystem entries. A small dedicated parser is preferable to letting the agent's tool layer do path resolution.
- Reuse `initStore` semantics carefully: today `index.ts` calls it once before ingest; a mid-session ingest must NOT wipe prior collections. `upsertChunks` already supports incremental adds, so just skip the re-init on subsequent ingests.
- ID collisions: PDF chunk ids are `${basename}#p${pageNum}` — two PDFs with the same basename in different directories will clash. Switch to a path-qualified id (relative to the ingest root, or a short hash prefix) before enabling multi-file PDF ingest.
- CSV grouping: `PROJ_ID` is synthesized from the filename for headerless CSVs. Multi-file ingest of headerless CSVs is fine as long as filenames are distinct (today's assumption is unchanged); document the constraint.
- Report shape: per file → `{path, kind: 'csv'|'pdf'|'skipped', result|error}`. The REPL renders a short table; the agent's tool surface (if exposed) returns the same structure.
- Keep the existing CLI flags working for scripted/non-interactive use; the natural-prompt path is additive.

**Out of scope for this item.** Persistence across REPL restarts, watch-mode re-ingest on file change, deduplication of re-ingested files (re-ingest currently overwrites by id — acceptable for now).

---

## 2. Improve answer format — confidence and groundedness expressed naturally

**Current behavior.** Every answer is a JSON object conforming to `AgentAnswerSchema` (`src/types.ts`): `answer` (string), `confidence: 'high'|'medium'|'low'`, `grounded_in_context: boolean`, `data_caveats[]`, `sources[]`. The CLI prints these as labeled fields. `confidence` and `grounded_in_context` end up reading as bare flags tacked onto the prose answer — they are accurate but not conversational.

**Required adjustment.** Make the user-visible answer carry confidence and groundedness as natural language, not as separate machine-style fields. The structured flags should remain available (useful for tests, telemetry, and any downstream programmatic consumer) but they should no longer be the primary way the user perceives those signals.

Examples of the target voice (illustrative, not prescriptive):

- High + grounded → "Based on the bid data for project 0676350, …" (no explicit `confidence: high` line).
- Medium → "The data supports this, though only three bidders are recorded, so the comparison is narrow: …"
- Low + ungrounded → "The ingested files don't contain enough evidence to answer this confidently — the plan set has no page mentioning drainage requirements, and the bid CSV doesn't include …"

**Two reinforcing changes.**

1. **System prompt** (`src/agent/system-prompt.ts`) — instruct the model to weave the confidence judgment and grounding state into the `answer` prose itself. Replace rule 5's "set confidence to low and state explicitly in the answer that the data does not support a firm answer" with guidance that the *prose* should already communicate that, and that the enum field is a secondary structured echo of what the prose already says.
2. **Renderer** (CLI / REPL output) — stop printing `confidence: …` and `grounded_in_context: …` as standalone lines. Surface them only when they materially disagree with the prose (a debugging affordance), or behind a `--verbose` / `:debug` REPL toggle. Caveats and sources remain visible — they carry concrete, citable detail the prose alone doesn't.

**Implementation notes.**

- Keep `AgentAnswerSchema` unchanged at the type level — downstream consumers and the retry-on-schema-mismatch path depend on the shape. The change is about *how the prompt elicits the answer text* and *how the CLI renders it*.
- Add a couple of few-shot examples in the system prompt showing the desired voice for each confidence level. The model currently treats `confidence` as a separate axis from the prose; examples will make the coupling explicit.
- Validation idea: an additional `tests/answer-voice.test.ts` that runs a fixed prompt through a mocked LLM and asserts the prose itself contains hedging language when `confidence !== 'high'`, instead of just trusting the field.
- Don't bury caveats — the existing rule (caveats live in `data_caveats[]`, not inside `answer`) still holds. The shift is only for confidence/groundedness.

**Out of scope for this item.** Streaming the answer, multi-turn clarification ("did you mean PROJ123 or PROJ456?"), redesigning `sources[]` rendering — those are separate refactors.

---

## 3. Sort `outlier_detection` rows by severity

**Current behavior.** `operationOutlierDetection` (`src/agent/tools.ts:348`) iterates groups in `getAllChunks('csv')` insertion order and collects `meta.outliers` flags in encounter order. The agent receives an unsorted list and tends to pick "the first few" — which can hide the most dramatic cases entirely. Concrete miss observed: with the corrected 121-row CSV, the agent reported BONDS/MAINTENANCE STONE/4" WHITE SOLID LINES/TRAFFIC CONTROL but **omitted the single biggest outlier in the file** (EVALUATION OF PAVEMENT MARKING RETROREFLECTIVITY at 23.3× min — the worst by an order of magnitude over everything it did mention).

**Required adjustment.** Sort the rows returned by `operationOutlierDetection` by severity, descending, before returning. Primary sort: ratio-to-min (or whichever flagged method produced the highest deviation score). Secondary sort: number of methods that fired (a flag caught by all three is "more confident" than one caught only by MAD). Tertiary: absolute `unitPr` desc, for stability.

**Implementation notes.**

- Computing the ratio per row requires either (a) carrying min-price into `OutlierFlag` at detection time, or (b) re-deriving it inside the tool from each group's bids. Option (a) is cleaner and aligns with item #4 below — do both together.
- Sort happens in the tool, not in the agent — the agent should be able to trust the list order and present items in the order received.
- Apply the same severity sort to the `outliers[]` array in CSV chunk metadata, so anything downstream (search results, debug output) sees a consistent worst-first order.

**Out of scope.** Pagination, `topK` for outliers (return all flags; the prompt change in item #5 handles enumeration).

---

## 4. Add `ratioToMin` (and per-method scores) to `OutlierFlag`

**Current behavior.** `OutlierFlag` (`src/types.ts`) carries `methods`, `deviation: 'high'|'low'`, and a `detail` string formatted as `"$X vs mean $Y, min $Z (flagged by: …)"`. The numeric ratio that drove the flag is buried in prose; the LLM has to do the division itself and reliably skips that step. Perplexity's "23.3× min", "12.7× min", "9.0× min" phrasings — which are the most domain-readable signal — come from explicit math the agent isn't doing.

**Required adjustment.** Promote the numeric signals out of `detail` into structured fields on `OutlierFlag`:

```ts
interface OutlierFlag {
  bidder: string;
  unitPr: number;
  deviation: 'high' | 'low';
  methods: ('iqr' | 'mad' | 'ratio_to_min')[];
  // NEW:
  ratioToMin: number;          // bid.unitPr / groupMin (always populated; even for non-ratio flags)
  madScore: number | null;     // |unitPr − median| / MAD; null when MAD === 0
  iqrDistance: number | null;  // signed distance from nearest fence (negative below, positive above); null when n < 3
  groupMin: number;
  groupMean: number;
  groupMedian: number;
  detail: string;              // keep — still useful for non-LLM debug output
}
```

The detection code in `src/ingest/outliers.ts` already computes most of these; it just doesn't surface them. The tool layer (`tools.ts` `OutlierDetectionRow`) should mirror them so the agent sees them in the response.

**Implementation notes.**

- Update `tests/outliers.test.ts` to assert the new numeric fields are populated and within tolerance for known inputs.
- Updating `OutlierFlag` is a type-breaking change; nothing outside `outliers.ts`, `csv-grouping.ts`, and `tools.ts` consumes it, so the blast radius is small.
- This change *enables* the severity sort in item #3 and the prompt change in item #5 — those three items are tightly coupled.

**Out of scope.** Renaming `ratio_to_min` to `ratio-to-min` in the raw enum (the display transform stays in `tools.ts` `transformMethodsForDisplay`).

---

## 5. Enumerate all flagged outliers, ranked, in the answer

**Current behavior.** The agent's answer for the deviation question ends with "Many more items show similar deviations according to different measures." — a hand-wavy hedge that omits real data the tool returned. The system prompt doesn't instruct the model to enumerate; it defaults to a "give a few examples" voice.

**Required adjustment.** Strengthen `src/agent/system-prompt.ts` rule 4 (the outlier rule) so the model:

1. Lists **every** flagged item the tool returned, not a sample.
2. Presents them in the order the tool returned them (which after item #3 is worst-first).
3. Uses the `ratioToMin` field from item #4 in the prose ("23× the minimum", "12.7× min", etc.).
4. Names the count up front ("The tool flagged 11 items …") so the user has a sense of scale.

**Implementation notes.**

- Add a few-shot example to the system prompt showing the desired enumeration voice — model behavior on enumeration rules is much stickier with an example than with imperative text alone.
- For very large flag sets (>20), allow a "showing top 20 by severity; N more flagged" hedge — but only above an explicit threshold, not as a default escape.
- This interacts with item #2 (natural confidence/groundedness): the count and severity figures already carry confidence implicitly. Avoid duplicating that with a separate `confidence: high` line.

**Out of scope.** Pagination, "show me more" follow-up handling, severity thresholds for de-emphasizing borderline flags (item #6 covers cross-cutting pattern observations separately).

---

## 6. Surface ENG_EST_UNIT_PR = 0 caveat in the prose itself

**Current behavior.** `src/agent/system-prompt.ts` rule 3 mandates populating `data_caveats[]` when ENG_EST_UNIT_PR = 0. The CSV ingestion path correctly records the caveat per-row (`csv.ts:218` `ENG_EST_CAVEAT`), and group-level caveats roll up into chunk metadata. But in the actual outlier-question answer the agent's prose never mentions the absent engineer estimate. Either the structured `data_caveats[]` field carries it and the CLI rendering hides it from the user's view, or the model is ignoring rule 3 outright. Either way, the user-visible answer is missing context that materially affects how outliers should be interpreted (without an engineer estimate, "deviation" is purely relative to the bidder group).

**Required adjustment.** Make the caveat appear in the prose `answer` field — not only in `data_caveats[]`. Two reinforcing changes:

1. **System prompt.** Add an explicit instruction: "When every row in the queried scope has ENG_EST_UNIT_PR = 0, state in the prose that 'no engineer estimate is available; deviations are relative to the bidder group only' — do not bury this in `data_caveats[]`." A few-shot example helps stick.
2. **Tool surface.** `analyzeBidItems` outlier rows and `summarize` results should include an aggregate `engineerEstimateAvailable: boolean` field summarizing whether *any* row in the analyzed scope has a non-zero ENG_EST_UNIT_PR. This gives the model a single explicit signal to consult, instead of inferring from per-row values.

**Implementation notes.**

- This is a concrete special case of item #2 (general confidence/groundedness in prose) — implement them together if the same PR.
- Test idea: a fixture CSV where every row has ENG_EST = 0, plus a mocked LLM response, asserts the prose contains "engineer estimate" or "ENG_EST" or equivalent phrasing.
- Don't *remove* the entry from `data_caveats[]` — downstream programmatic consumers still benefit from the structured signal. The change is "in addition to", not "instead of".

**Out of scope.** Other caveat categories (low-confidence OCR, missing chunks) — same pattern applies but each has its own phrasing nuance; handle in follow-ups.

---

## 7. Cross-project pattern recognition for repeated `itemDesc`

**Current behavior.** Each `(PROJ_ID, ITEM_NO)` group is analyzed in isolation. When the same item description appears across multiple projects (e.g. TRAFFIC CONTROL flagged in projects 0676350, 5275280, 5576220 in the real data), the agent reports each flag separately and misses the pattern entirely. Perplexity called this out explicitly: "TRAFFIC CONTROL across all three projects shows consistent spread …". That observation is *not derivable from a single group's metadata*; it requires aggregating across groups.

**Required adjustment.** Add a cross-group aggregation operation — either as a new `analyzeBidItems` operation (`cross_project_outliers`) or as additional fields on the existing `outlier_detection` response.

Concrete shape:

```ts
{
  operation: 'outlier_detection',
  rows: [...],                  // per-flag rows, severity-sorted (item #3)
  count: 11,
  patterns: [                   // NEW: cross-group aggregations
    {
      itemDesc: 'TRAFFIC CONTROL',
      flaggedInProjects: ['0676350', '5275280', '5576220'],
      flagCount: 3,
      maxRatioToMin: 7.3,
    },
    ...
  ],
}
```

The system prompt's outlier rule (after item #5) should instruct the model: "When `patterns` is non-empty, mention each pattern as a separate paragraph — these are higher-signal observations than individual flags."

**Implementation notes.**

- Item-description normalization is a real concern: "TRAFFIC CONTROL" vs "TRAFFIC CONTROL FOR PROJECT" should probably group. Start with exact-match equality; punt fuzzy matching to "what I'd do with more time" in the README.
- Requires `itemDesc` to be the join key, not `itemNo` — different projects can have different `itemNo`s for the same item. Confirm against the sample data before committing to a key choice.
- `patterns` is empty when no `itemDesc` is flagged in more than one project — keep the field present-but-empty so the response shape is stable.

**Out of scope.** Time-series patterns across `LET_DT`, bidder-behavior patterns (does Palmetto consistently bid high on bonds across all projects?). Both are reachable from this data but would balloon the scope.
