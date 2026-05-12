/**
 * Ambient declaration for `wink-bm25-text-search`.
 *
 * The package ships only as CommonJS without TypeScript types. We use a tiny
 * surface (`defineConfig`, `definePrepTasks`, `addDoc`, `consolidate`,
 * `search`) and the engine instance is opaque to the rest of the codebase
 * (only `bm25.ts` touches it), so `any` for the factory result is fine.
 *
 * Reference: `node_modules/wink-bm25-text-search/src/wink-bm25-text-search.js`.
 */
declare module 'wink-bm25-text-search' {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const bm25: () => any;
  export default bm25;
}
