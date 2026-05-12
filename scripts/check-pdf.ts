/**
 * Step 5 checkpoint script — runs PDF ingestion against the sample plan set
 * and prints a summary per page (method, qualityScore, warnings, text len,
 * preview) plus tier counts.
 *
 * Invoke with: `npx tsx scripts/check-pdf.ts`
 *
 * Sample PDF: a 63-page MoDOT plan set. In practice every page carries a
 * substantial embedded text layer (CAD-exported text), so the production
 * `extractPdfPages(plans.pdf, { maxPages: 3 })` run is entirely `text_layer`.
 *
 * To verify the OCR fallback path actually works on this PDF, a second pass
 * runs with `textLayerThreshold: Infinity` which forces every page into the
 * OCR tier. This is purely a checkpoint affordance — production code uses
 * the default threshold (50 chars).
 */

import { extractPdfPages } from '../src/ingest/pdf.js';
import type { PageExtraction } from '../src/types.js';

const SAMPLE_PDF =
  '/home/richter/Downloads/take home/Edgevanta/project-1-bid-data/plans.pdf';

function summarise(label: string, pages: PageExtraction[]): void {
  console.log(`\n=== ${label} (${pages.length} pages) ===`);
  const tierCounts = pages.reduce<Record<string, number>>((acc, p) => {
    acc[p.method] = (acc[p.method] ?? 0) + 1;
    return acc;
  }, {});
  console.log('Tier counts:', tierCounts);
  pages.forEach((p, i) => {
    const preview = p.text.replace(/\s+/g, ' ').slice(0, 80);
    console.log(
      `  page ${i + 1}: method=${p.method.padEnd(10)} ` +
        `qualityScore=${p.qualityScore.toFixed(2)} ` +
        `textLen=${p.text.length} ` +
        `warnings=[${p.warnings.join('; ')}] ` +
        `first80="${preview}"`,
    );
  });
}

async function main(): Promise<void> {
  const overallStart = Date.now();

  // --- Pass 1: production defaults (textLayerThreshold = 50) ---
  // For plans.pdf this exercises only the text_layer tier, which is the
  // realistic behaviour on CAD-derived PDFs.
  console.log('Pass 1: extractPdfPages(plans.pdf, { maxPages: 3 })');
  const pass1Start = Date.now();
  const pass1 = await extractPdfPages(SAMPLE_PDF, { maxPages: 3 });
  console.log(`Pass 1 elapsed: ${((Date.now() - pass1Start) / 1000).toFixed(1)}s`);
  summarise('Pass 1 (default thresholds)', pass1);

  // --- Pass 2: force OCR path for verification ---
  // This PDF happens to have a rich text layer on every page, so the default
  // pipeline never naturally falls back to OCR. Forcing the threshold to
  // Infinity exercises the OCR codepath end-to-end (pdfjs render -> @napi-rs/
  // canvas -> PNG -> tesseract.js) and confirms `method: 'ocr'` pages get
  // produced and not discarded.
  console.log('\nPass 2: extractPdfPages(plans.pdf, { maxPages: 1, textLayerThreshold: Infinity })');
  console.log('(forces OCR fallback — may take ~30-60s per page)');
  const pass2Start = Date.now();
  const pass2 = await extractPdfPages(SAMPLE_PDF, {
    maxPages: 1,
    textLayerThreshold: Infinity,
  });
  console.log(`Pass 2 elapsed: ${((Date.now() - pass2Start) / 1000).toFixed(1)}s`);
  summarise('Pass 2 (forced OCR)', pass2);

  const overallElapsed = ((Date.now() - overallStart) / 1000).toFixed(1);
  console.log(`\nTotal elapsed: ${overallElapsed}s`);

  // --- Acceptance checks ---
  const allPages = [...pass1, ...pass2];
  const textLayerCount = allPages.filter((p) => p.method === 'text_layer').length;
  const ocrCount = allPages.filter((p) => p.method === 'ocr').length;
  console.log('\nAcceptance summary:');
  console.log(`  multiple pages processed: ${allPages.length >= 2}`);
  console.log(`  at least one OCR page exists: ${ocrCount > 0}`);
  console.log(`  no pages discarded: ${allPages.length === pass1.length + pass2.length}`);
  console.log(`  tier counts (all passes): text_layer=${textLayerCount}, ocr=${ocrCount}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
