/**
 * CSV ingestion — parse a bid tabulation, never drop rows.
 *
 * Per brief §CSV Ingestion + plan §4 step 3:
 * - papaparse with `header: true, skipEmptyLines: true` when a header line
 *   is detected; otherwise fall back to positional column synthesis.
 * - Each row gets pre-cleaned (strip `$`, `,`, whitespace) before Zod coercion.
 * - Zod parse failures DO NOT discard the row — we salvage what we can,
 *   setting the offending numeric to 0 and recording a caveat.
 * - `ENG_EST_UNIT_PR === 0` adds the engineer-estimate caveat (informational,
 *   does NOT lower qualityScore — the brief flags it because *every* sample
 *   row has it, so it would otherwise drag every row's quality to ~0.9).
 * - qualityScore: 1.0 minus 0.1 per non-engineer-estimate caveat, clamped [0,1].
 *
 * ---
 * Brief/spec divergence (intentional):
 *
 * The brief enumerates 13 named columns (PROJ_ID, LET_DT, CNTY, ITEM_NO,
 * ITEM_DESC, UNIT, QTY, ENG_EST_UNIT_PR, UNIT_PR, EXT_AMT, BIDDER, BID_RANK,
 * BID_TOTAL) and `BidRowSchema` mirrors that exactly. The spec however says:
 *
 *   "Column names may be abbreviated, inconsistent, or domain-specific. Some
 *    fields may be empty or contain unexpected formats. We do not document
 *    the columns. Part of the test is figuring out the data."
 *
 * The provided sample (sample_bid_tabulation.csv) is HEADERLESS with 9-10
 * positional columns (a stray leading empty/tab column appears on some
 * rows). Strict enforcement of `BidRowSchema` against this file would drop
 * every row, defeating the pipeline's purpose. So we do BOTH: schema is
 * still applied to files that DO have a header row matching the brief, and
 * positional synthesis kicks in for headerless files. `BidRowSchema` remains
 * the post-synthesis validation gate — we just fill in the synthetic fields
 * BEFORE Zod sees them so a headerless row can still produce a valid BidRow.
 */

import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import Papa from 'papaparse';
import { z } from 'zod';
import { BidRowSchema, type BidRow } from '../types.js';

export interface ParsedCsvRow {
  row: BidRow;
  caveats: string[];
  qualityScore: number;
}

/** Field names that must be numeric per BidRowSchema. */
const NUMERIC_FIELDS = [
  'QTY',
  'ENG_EST_UNIT_PR',
  'UNIT_PR',
  'EXT_AMT',
  'BID_RANK',
  'BID_TOTAL',
] as const;

const STRING_FIELDS = [
  'PROJ_ID',
  'LET_DT',
  'CNTY',
  'ITEM_NO',
  'ITEM_DESC',
  'UNIT',
  'BIDDER',
] as const;

/** Union of every brief-defined column name, normalized to upper-case. */
const KNOWN_COLUMN_NAMES = new Set<string>([
  ...NUMERIC_FIELDS,
  ...STRING_FIELDS,
]);

const ENG_EST_CAVEAT = 'Engineer estimate unavailable';
const LAYOUT_INFERRED_CAVEAT = 'Column layout inferred — verify mapping';
const PROJ_ID_SYNTHESIZED_CAVEAT = 'PROJ_ID synthesized from filename';
const ITEM_NO_SYNTHESIZED_CAVEAT = 'ITEM_NO synthesized from ITEM_DESC';

/**
 * Positional fallback mapping for headerless CSVs. Observed from the sample
 * (sample_bid_tabulation.csv) after dropping any leading empty/tab column:
 *
 *   col 0: ITEM_DESC     (e.g. "YELLOW BROKEN LINES(GAPS EXC) - FAST DRY PAINT")
 *   col 1: UNIT          (e.g. "LF", "EA")
 *   col 2: QTY           (e.g. 156172.0)
 *   col 3: ENG_EST_UNIT_PR (0.0 throughout the sample)
 *   col 4: BIDDER        (e.g. "ALPHA SPACE CONTROL, LLC")
 *   col 5: BID_RANK      (e.g. 3)
 *   col 6: UNIT_PR       (e.g. 0.11)
 *   col 7: EXT_AMT       (e.g. 17178.92)
 *   col 8: BID_TOTAL     (e.g. 2597192.89)
 *
 * PROJ_ID, ITEM_NO, LET_DT, CNTY are not present in the sample and are
 * synthesized (PROJ_ID from filename, ITEM_NO from a stable hash of
 * ITEM_DESC, the rest default to '').
 */
const POSITIONAL_FALLBACK: readonly string[] = [
  'ITEM_DESC',
  'UNIT',
  'QTY',
  'ENG_EST_UNIT_PR',
  'BIDDER',
  'BID_RANK',
  'UNIT_PR',
  'EXT_AMT',
  'BID_TOTAL',
];

/** Strip `$`, commas, surrounding whitespace from a numeric-like string. */
function cleanNumericString(value: unknown): unknown {
  if (typeof value !== 'string') return value;
  const stripped = value.replace(/\$/g, '').replace(/,/g, '').trim();
  return stripped;
}

/** Coerce a value to a number for the salvage path; returns NaN on failure. */
function coerceNumber(value: unknown): number {
  if (typeof value === 'number') return value;
  if (value === null || value === undefined) return NaN;
  if (typeof value !== 'string') return NaN;
  const trimmed = value.trim();
  if (trimmed === '') return NaN;
  const n = Number(trimmed);
  return n;
}

/**
 * Pre-clean a raw row: numeric fields get `$` / `,` stripped; all string
 * fields get trimmed. Unknown columns are preserved (passthrough).
 */
function preCleanRow(raw: Record<string, unknown>): Record<string, unknown> {
  const cleaned: Record<string, unknown> = { ...raw };
  for (const field of NUMERIC_FIELDS) {
    if (field in cleaned) {
      cleaned[field] = cleanNumericString(cleaned[field]);
    }
  }
  for (const field of STRING_FIELDS) {
    const v = cleaned[field];
    if (typeof v === 'string') cleaned[field] = v.trim();
  }
  return cleaned;
}

/**
 * Salvage a row that failed Zod parse. For each numeric field, try to coerce;
 * on failure, default to 0 and record `"Could not parse <field>"`. String
 * fields default to '' if missing. Unknown columns are preserved.
 *
 * The result is forced through the schema (with safe defaults) so callers
 * always receive a valid `BidRow`.
 */
function salvageRow(
  raw: Record<string, unknown>,
  _parseError: z.ZodError,
): { row: BidRow; salvageCaveats: string[] } {
  const salvageCaveats: string[] = [];

  const salvaged: Record<string, unknown> = { ...raw };

  for (const field of NUMERIC_FIELDS) {
    const coerced = coerceNumber(salvaged[field]);
    if (Number.isFinite(coerced)) {
      salvaged[field] = coerced;
    } else {
      // Default to 0 so the row survives; record a caveat so downstream
      // consumers know this number is fabricated, not measured.
      salvaged[field] = 0;
      salvageCaveats.push(`Could not parse ${field}`);
    }
  }

  for (const field of STRING_FIELDS) {
    if (typeof salvaged[field] !== 'string') {
      salvaged[field] = salvaged[field] == null ? '' : String(salvaged[field]);
    }
  }

  // Second pass through the schema. With salvaged defaults this should always
  // succeed; if it somehow doesn't, fall through to the assertion below.
  const reparsed = BidRowSchema.safeParse(salvaged);
  if (reparsed.success) {
    return { row: reparsed.data, salvageCaveats };
  }

  // Last-resort: cast the salvaged record. The schema only checks shape, and
  // we've filled every required field — this branch is defensive belt-and-
  // braces and should be unreachable for any realistic input.
  return { row: salvaged as BidRow, salvageCaveats };
}

/** Compute qualityScore from caveats. */
function computeQualityScore(caveats: string[]): number {
  const demerits = caveats.filter((c) => c !== ENG_EST_CAVEAT).length;
  const score = 1.0 - 0.1 * demerits;
  return Math.max(0, Math.min(1, score));
}

/** Parse one cleaned raw row into a ParsedCsvRow. */
export function parseRow(
  raw: Record<string, unknown>,
  extraCaveats: readonly string[] = [],
): ParsedCsvRow {
  const cleaned = preCleanRow(raw);
  const caveats: string[] = [...extraCaveats];

  const result = BidRowSchema.safeParse(cleaned);
  let row: BidRow;
  if (result.success) {
    row = result.data;
  } else {
    const { row: salvaged, salvageCaveats } = salvageRow(cleaned, result.error);
    row = salvaged;
    caveats.push(...salvageCaveats);
  }

  if (row.ENG_EST_UNIT_PR === 0) {
    caveats.push(ENG_EST_CAVEAT);
  }

  return { row, caveats, qualityScore: computeQualityScore(caveats) };
}

/**
 * Header detection: parse the first non-empty line as a CSV record and check
 * whether any of its tokens (normalized to upper-case) matches a known brief
 * column name. If none match, the file is treated as headerless.
 */
function detectHasHeader(text: string): boolean {
  const firstLineEnd = text.search(/\r?\n/);
  const firstLine =
    firstLineEnd === -1 ? text : text.slice(0, firstLineEnd);
  if (firstLine.trim() === '') return false;

  const probe = Papa.parse<string[]>(firstLine, {
    header: false,
    skipEmptyLines: true,
  });
  const tokens = probe.data[0];
  if (!tokens || tokens.length === 0) return false;

  for (const t of tokens) {
    const normalized = typeof t === 'string' ? t.trim().toUpperCase() : '';
    if (KNOWN_COLUMN_NAMES.has(normalized)) return true;
  }
  return false;
}

/** 8-char crypto hash of ITEM_DESC — stable across runs, unique per item. */
function hashItemDesc(desc: string): string {
  return createHash('sha256').update(desc).digest('hex').slice(0, 8);
}

/**
 * Build a synthesized record from a positional row. Drops a leading column
 * iff it's empty (the sample has a stray leading tab on some rows). Pads
 * short rows with '' so positional access never throws.
 */
function rowFromPositional(
  cells: readonly string[],
  projIdFromFile: string,
): Record<string, unknown> {
  // Drop one leading empty/whitespace column if present — the sample has
  // a stray leading tab/empty cell on most rows.
  let positional: readonly string[] = cells;
  const first = positional[0];
  if (typeof first === 'string' && first.trim() === '') {
    positional = positional.slice(1);
  }

  const record: Record<string, unknown> = {};
  for (let i = 0; i < POSITIONAL_FALLBACK.length; i++) {
    const colName = POSITIONAL_FALLBACK[i];
    if (colName === undefined) continue;
    const cell = positional[i];
    record[colName] = cell ?? '';
  }

  const itemDesc =
    typeof record.ITEM_DESC === 'string' ? record.ITEM_DESC.trim() : '';

  // Synthesized IDs — see caveats added by the caller.
  record.PROJ_ID = projIdFromFile;
  record.ITEM_NO = hashItemDesc(itemDesc);
  // Brief columns the sample doesn't carry — default to empty string.
  record.LET_DT = '';
  record.CNTY = '';

  return record;
}

/**
 * Parse a CSV file path into validated, salvaged rows. Never drops a row.
 *
 * Header-detection branches:
 *  - If the first line contains at least one known brief column name, we
 *    parse with `header: true` (the original path; `BidRowSchema` validates).
 *  - Otherwise we parse with `header: false`, apply `POSITIONAL_FALLBACK`,
 *    synthesize PROJ_ID/ITEM_NO, and attach `Column layout inferred …`
 *    plus the synthesis caveats to every row.
 */
export async function parseCsv(filePath: string): Promise<ParsedCsvRow[]> {
  const text = await readFile(filePath, 'utf8');

  if (detectHasHeader(text)) {
    const parsed = Papa.parse<Record<string, unknown>>(text, {
      header: true,
      skipEmptyLines: true,
    });
    // papaparse `errors` are non-fatal in header mode; we don't bail on them —
    // each row is still given to us in `data` and is salvageable downstream.
    return parsed.data.map((raw) => parseRow(raw));
  }

  // Headerless path. The provided sample has a stray leading tab character
  // on most lines that, because the next character is a `"`, sticks to
  // column 0 under default Papa settings (it isn't seen as a separate empty
  // column). Strip a single leading tab from each line before parsing so
  // ITEM_DESC unquotes cleanly. The drop-leading-empty-cell heuristic in
  // `rowFromPositional` remains as a safety net for files that DO present
  // a true empty leading column.
  const projIdFromFile = path.basename(filePath).replace(/\.csv$/i, '');
  const detabbed = text
    .split(/\r?\n/)
    .map((line) => (line.startsWith('\t') ? line.slice(1) : line))
    .join('\n');
  const parsed = Papa.parse<string[]>(detabbed, {
    header: false,
    skipEmptyLines: true,
  });

  const inferredCaveats: readonly string[] = [
    LAYOUT_INFERRED_CAVEAT,
    PROJ_ID_SYNTHESIZED_CAVEAT,
    ITEM_NO_SYNTHESIZED_CAVEAT,
  ];

  return parsed.data.map((cells) => {
    const record = rowFromPositional(cells, projIdFromFile);
    return parseRow(record, inferredCaveats);
  });
}
