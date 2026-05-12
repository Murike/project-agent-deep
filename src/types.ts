import { z } from 'zod';

/**
 * BidRowSchema — matches the 13 columns of the bid tabulation CSV
 * (per brief §CSV Ingestion).
 *
 * `.passthrough()` keeps any unknown columns in future files so we never
 * silently drop data. String fields stay strings; numeric fields use
 * `z.coerce.number()` because CSV values arrive as strings.
 */
export const BidRowSchema = z
  .object({
    PROJ_ID: z.string(),
    LET_DT: z.string(),
    CNTY: z.string(),
    ITEM_NO: z.string(),
    ITEM_DESC: z.string(),
    UNIT: z.string(),
    QTY: z.coerce.number(),
    ENG_EST_UNIT_PR: z.coerce.number(),
    UNIT_PR: z.coerce.number(),
    EXT_AMT: z.coerce.number(),
    BIDDER: z.string(),
    BID_RANK: z.coerce.number(),
    BID_TOTAL: z.coerce.number(),
  })
  .passthrough();

export type BidRow = z.infer<typeof BidRowSchema>;

/**
 * OutlierFlag — emitted by `detectOutliers` (brief §Outlier Detection).
 * `methods` records which of the three detectors fired so the agent can
 * cite them in its answer ("flagged by IQR and ratio-to-min").
 */
export interface OutlierFlag {
  bidder: string;
  unitPr: number;
  deviation: 'high' | 'low';
  methods: Array<'iqr' | 'mad' | 'ratio_to_min'>;
  detail: string;
}

/**
 * PageExtraction — per-page result of PDF ingestion (brief §PDF Ingestion).
 * `method` records whether the text came from the embedded text layer or
 * from OCR; `qualityScore` is OCR confidence (0–1), 1.0 for text-layer pages.
 */
export interface PageExtraction {
  text: string;
  method: 'text_layer' | 'ocr';
  qualityScore: number;
  warnings: string[];
}

/**
 * AgentAnswerSchema — every final answer from the agent must conform
 * (brief §Agent Answer Schema). `data_caveats` surfaces missing/low-quality
 * data; `sources` cites the chunks the answer relies on.
 */
export const AgentAnswerSchema = z.object({
  answer: z.string(),
  confidence: z.enum(['high', 'medium', 'low']),
  grounded_in_context: z.boolean(),
  data_caveats: z.array(z.string()),
  sources: z.array(
    z.object({
      type: z.enum(['csv_row', 'pdf_chunk']),
      reference: z.string(),
    }),
  ),
});

export type AgentAnswer = z.infer<typeof AgentAnswerSchema>;
