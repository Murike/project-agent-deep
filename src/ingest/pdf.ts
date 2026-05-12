/**
 * PDF ingestion with tiered fallback (brief §PDF Ingestion + plan §4 step 5).
 *
 * For each page:
 *   1. Attempt text-layer extraction via `pdfjs-dist.getTextContent()`,
 *      joining items with spaces and trimming.
 *   2. If extracted text length > `textLayerThreshold` (default 50) chars,
 *      return `{ text, method: 'text_layer', qualityScore: 1.0, warnings: [] }`.
 *   3. Otherwise fall back to OCR: render the page to a PNG buffer at the
 *      configured scale and pass it to `tesseract.js`.
 *      `qualityScore = data.confidence / 100`. When `qualityScore < 0.6`
 *      the page is tagged with the "Low OCR confidence" warning (and downstream
 *      code can treat that as the `low_confidence: true` marker).
 *
 * Returned array has one `PageExtraction` per processed page in page-order
 * (index 0 = page 1). NO pages are ever discarded — low-confidence pages still
 * appear in the output, just with a warning attached so the agent can caveat
 * its answer.
 *
 * ---
 * PDF -> image rendering (Option A from plan):
 *
 * Uses pdfjs-dist's Node-supported `render()` against a `@napi-rs/canvas`
 * canvas. `@napi-rs/canvas` ships prebuilt native binaries (no system
 * Cairo/Pango required) and is the canvas backend `pdfjs-dist` documents for
 * Node — pdfjs's own `NodeCanvasFactory` requires it via `require()`. It is
 * already present in `node_modules` as a transitive dependency of
 * `pdfjs-dist`, so no extra install is needed.
 *
 * Other options considered:
 *  - Option B (WASM rasterizer subprocess): adds a process + WASM dependency.
 *  - Option C (manual RGBA + hand-rolled PNG encoder): viable but slow and
 *    unproductive when @napi-rs/canvas is already on disk.
 *
 * ---
 * Tesseract worker lifecycle:
 *
 * A single worker is lazily initialized on the first OCR page (so PDFs whose
 * pages all have rich text layers never pay the worker-init cost ~400ms +
 * ~10MB language data download). The worker is terminated by `extractPdfPages`
 * before returning. Callers do NOT need to call any shutdown helper.
 *
 * Cold-start tradeoff: each `extractPdfPages` invocation that triggers OCR
 * pays the init cost once. For the CLI's single-shot ingest at startup that
 * is the desired behaviour.
 */
import { readFile } from 'node:fs/promises';
import { createWorker, type Worker as TesseractWorker } from 'tesseract.js';
import type { PageExtraction } from '../types.js';

/** Threshold below which the text-layer extraction is considered too thin and OCR kicks in. */
const DEFAULT_TEXT_LAYER_THRESHOLD = 50;

/** Render scale for OCR. 2x balances clarity against memory cost on large drawing pages. */
const DEFAULT_RENDER_SCALE = 2;

/** Pages whose OCR confidence drops below this get a warning attached. */
const LOW_CONFIDENCE_THRESHOLD = 0.6;

/**
 * Options for `extractPdfPages`.
 *
 * `maxPages` caps the work — handy for checkpoints when OCR is slow.
 * `textLayerThreshold` is overridable for testing the OCR fallback path on
 * PDFs whose text layers are unusually rich.
 * `renderScale` scales the OCR raster; higher = clearer but more memory.
 */
export interface ExtractPdfPagesOptions {
  maxPages?: number;
  textLayerThreshold?: number;
  renderScale?: number;
}

/**
 * Extract text from every page of `filePath`, tier-falling-back to OCR when
 * the text layer is too thin. Resolves to one `PageExtraction` per page in
 * page-order.
 */
export async function extractPdfPages(
  filePath: string,
  opts: ExtractPdfPagesOptions = {},
): Promise<PageExtraction[]> {
  const textLayerThreshold = opts.textLayerThreshold ?? DEFAULT_TEXT_LAYER_THRESHOLD;
  const renderScale = opts.renderScale ?? DEFAULT_RENDER_SCALE;

  // Dynamic import keeps the heavy pdfjs module (and its eager font init) out
  // of any cold path that doesn't actually need it.
  const pdfjs = await import('pdfjs-dist/legacy/build/pdf.mjs');

  const data = await readFile(filePath);
  const doc = await pdfjs.getDocument({ data: new Uint8Array(data) }).promise;

  const pageCount =
    typeof opts.maxPages === 'number'
      ? Math.min(opts.maxPages, doc.numPages)
      : doc.numPages;

  // Lazy: only initialised when at least one page actually needs OCR.
  // Held in a single-slot object so the closure can mutate it without
  // TS's control-flow analysis narrowing it to `null` after the
  // `for`-loop reassigns through the closure.
  const workerSlot: { current: TesseractWorker | null } = { current: null };
  const ensureWorker = async (): Promise<TesseractWorker> => {
    if (workerSlot.current) return workerSlot.current;
    workerSlot.current = await createWorker('eng');
    return workerSlot.current;
  };

  const out: PageExtraction[] = [];
  try {
    for (let pageNum = 1; pageNum <= pageCount; pageNum++) {
      const page = await doc.getPage(pageNum);
      try {
        const extraction = await extractSinglePage(
          page,
          textLayerThreshold,
          renderScale,
          ensureWorker,
        );
        out.push(extraction);
      } finally {
        // Free the per-page native resources held by pdfjs.
        page.cleanup();
      }
    }
  } finally {
    // Always terminate worker + destroy the document, even if a page throws.
    if (workerSlot.current) {
      await workerSlot.current.terminate();
    }
    await doc.destroy();
  }

  return out;
}

/**
 * Extract one page: text-layer first, OCR fallback. Pure-ish — depends only
 * on the page handle and the lazy worker factory.
 *
 * The pdfjs `PDFPageProxy` type is brought in dynamically; treating it as
 * `unknown` here would force pervasive casts in the caller, so we accept it
 * as `any` at the boundary — the surface we touch (`getTextContent`,
 * `getViewport`, `render`) is well-defined by the pdfjs docs.
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
async function extractSinglePage(
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  page: any,
  textLayerThreshold: number,
  renderScale: number,
  ensureWorker: () => Promise<TesseractWorker>,
): Promise<PageExtraction> {
  // --- Tier 1: text layer ---
  const content = await page.getTextContent();
  const text = content.items
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    .map((item: any) => (typeof item.str === 'string' ? item.str : ''))
    .join(' ')
    .trim();

  if (text.length > textLayerThreshold) {
    return {
      text,
      method: 'text_layer',
      qualityScore: 1.0,
      warnings: [],
    };
  }

  // --- Tier 2: OCR fallback ---
  // Render the page at the configured scale via @napi-rs/canvas. pdfjs's own
  // Node canvas factory `require`s @napi-rs/canvas internally — calling it
  // explicitly here keeps imports tidy under ESM.
  const canvasModule = await import('@napi-rs/canvas');
  const viewport = page.getViewport({ scale: renderScale });
  const canvas = canvasModule.createCanvas(viewport.width, viewport.height);
  // The @napi-rs/canvas 2D context type is compatible with pdfjs's expected
  // CanvasRenderingContext2D shape for rendering purposes; cast at this single
  // boundary to keep the rest of the function strongly typed.
  const renderTask = page.render({
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    canvasContext: canvas.getContext('2d') as any,
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    canvas: canvas as any,
    viewport,
  });
  await renderTask.promise;

  const pngBuffer: Buffer = await canvas.encode('png');

  const worker = await ensureWorker();
  const { data } = await worker.recognize(pngBuffer);

  const qualityScore = data.confidence / 100;
  const warnings =
    qualityScore < LOW_CONFIDENCE_THRESHOLD
      ? ['Low OCR confidence — content may be inaccurate']
      : [];

  return {
    text: data.text,
    method: 'ocr',
    qualityScore,
    warnings,
  };
}
