/**
 * Agent loop (brief §Agent Loop + plan §4 step 8 + §5).
 *
 * Wraps the Vercel AI SDK's `generateText` into a single async function:
 *
 *   askAgent(query)
 *     → { answer: AgentAnswer, toolCalls: string[], rawText: string }
 *
 * Contract:
 *   - The returned `answer` is ALWAYS a valid `AgentAnswer` (never throws on
 *     parse failure). Three paths to that contract:
 *       1. Happy path — final model text parses as JSON + AgentAnswerSchema.
 *       2. Retry path — schema parse fails, one follow-up generateText call
 *          with an explicit "your prior message did not match the schema"
 *          instruction. If THAT parses, return it.
 *       3. Fallback — even retry fails. Return a low-confidence skeleton
 *          (`confidence: 'low'`, `grounded_in_context: false`,
 *          `data_caveats: ['Schema parse failure ...']`, `sources: []`) so the
 *          caller still receives the schema shape.
 *   - `toolCalls` lists tool names invoked in order across all steps. Useful
 *     for the REPL trace (plan §4 step 9) and for tests asserting the agent
 *     used the right tool for the right question.
 *   - `rawText` is whatever the model finished with — surfaced for debugging
 *     when the schema parse fails.
 *
 * ---
 * AI SDK v6 API notes (verified against `node_modules/ai/dist/index.d.ts`,
 * version 6.0.177):
 *
 *   - `maxSteps` is GONE. The replacement is `stopWhen: stepCountIs(N)`. Both
 *     are imported from the top-level `ai` package. `stepCountIs(10)` mirrors
 *     the plan's "maxSteps: 10" requirement: it stops the tool loop when 10
 *     LLM steps have completed. The loop also halts naturally when the model
 *     stops emitting tool calls — `stepCountIs` is the safety cap, not the
 *     primary termination signal.
 *   - `tools` is an object map of `{ name: tool() instance, ... }` (matches
 *     what `src/agent/tools.ts` already exports as `tools`).
 *   - Tool-call extraction: each step in `result.steps` has a `toolCalls`
 *     array of `TypedToolCall<TOOLS>`. Each entry has `toolName: string`
 *     (line 695, 704 of `ai/dist/index.d.ts`). We concatenate `.toolName`
 *     across `result.steps[*].toolCalls[*]` to recover the call order.
 *
 * ---
 * Why two passes for the retry?
 *
 * The brief specifies a single retry cap. The first pass uses the original
 * tools + system; the model may already have all the tool results it needs,
 * so the retry is a text-shaping call only. We still pass the tools so the
 * model can call them again if it really needs more data — but in practice
 * the model just reformats its prior answer when the system prompt is
 * adjusted to "your last reply was not valid JSON; return only JSON".
 */
import { generateText, stepCountIs } from 'ai';
import { openai } from '@ai-sdk/openai';
import { tools } from './tools.js';
import { SYSTEM_PROMPT } from './system-prompt.js';
import { AgentAnswerSchema, type AgentAnswer } from '../types.js';

/** Plan §8.5 — Vercel AI SDK iteration cap. Stops the tool loop after 10 LLM steps. */
const MAX_STEPS = 10;

/** Default model id (brief §Tech Stack — reasoning LLM is `gpt-4o`). */
const DEFAULT_MODEL_ID = 'gpt-4o';

/** Public response shape of `askAgent`. */
export interface AskAgentResult {
  /** Always present, always schema-valid (may be the low-confidence fallback). */
  answer: AgentAnswer;
  /** Tool names in the order the model invoked them. Empty when no tool ran. */
  toolCalls: string[];
  /** The raw final-step text from `generateText` — surfaced for debugging. */
  rawText: string;
}

/**
 * Strip a single ```json …``` fence (or plain ``` …```) from `text` if present.
 * Models often ignore "no markdown" instructions on the first try; rather than
 * burn a retry round-trip on a cosmetic miss, we peel one layer of fences off
 * before attempting the schema parse. Returns the input unchanged if no fence
 * is present.
 */
function stripCodeFence(text: string): string {
  const trimmed = text.trim();
  // Match ```<optional lang>\n ... ``` (first fence wins, lazy match).
  const fenced = trimmed.match(/^```(?:json|JSON)?\s*\n?([\s\S]*?)\n?```$/);
  if (fenced && typeof fenced[1] === 'string') {
    return fenced[1].trim();
  }
  return trimmed;
}

/**
 * Try to parse `text` as a JSON object that satisfies `AgentAnswerSchema`.
 * Returns the parsed `AgentAnswer` on success, or `null` on any failure
 * (JSON.parse throws, or Zod's safeParse fails). Never throws.
 */
function tryParseAgentAnswer(text: string): AgentAnswer | null {
  if (typeof text !== 'string' || text.trim() === '') return null;
  const stripped = stripCodeFence(text);
  try {
    const obj: unknown = JSON.parse(stripped);
    const parsed = AgentAnswerSchema.safeParse(obj);
    return parsed.success ? parsed.data : null;
  } catch {
    return null;
  }
}

/**
 * Compose the low-confidence fallback that's returned when both the primary
 * model response and the retry fail to produce schema-valid JSON. The raw
 * text is preserved in `answer` so the user/REPL still sees something useful,
 * and the caveat array advertises the parse failure so it's not silent.
 */
function buildFallbackAnswer(rawText: string): AgentAnswer {
  return {
    answer: rawText,
    confidence: 'low',
    grounded_in_context: false,
    data_caveats: ['Schema parse failure — raw model output returned'],
    sources: [],
  };
}

/**
 * Extract tool-call names across every step of a `generateText` result,
 * preserving call order. `result.steps[i].toolCalls[j].toolName` is the
 * canonical field per `ai/dist/index.d.ts` (StepResult.toolCalls →
 * TypedToolCall.toolName).
 *
 * The parameter is typed loosely (`unknown` plus a narrow check) rather than
 * `Awaited<ReturnType<typeof generateText>>` so this utility stays usable
 * from tests that mock `generateText` with a simpler shape.
 */
function extractToolCallNames(result: unknown): string[] {
  const names: string[] = [];
  if (
    typeof result !== 'object' ||
    result === null ||
    !('steps' in result) ||
    !Array.isArray((result as { steps: unknown }).steps)
  ) {
    return names;
  }
  const steps = (result as { steps: Array<unknown> }).steps;
  for (const step of steps) {
    if (
      typeof step !== 'object' ||
      step === null ||
      !('toolCalls' in step) ||
      !Array.isArray((step as { toolCalls: unknown }).toolCalls)
    ) {
      continue;
    }
    const calls = (step as { toolCalls: Array<unknown> }).toolCalls;
    for (const c of calls) {
      if (
        typeof c === 'object' &&
        c !== null &&
        'toolName' in c &&
        typeof (c as { toolName: unknown }).toolName === 'string'
      ) {
        names.push((c as { toolName: string }).toolName);
      }
    }
  }
  return names;
}

/**
 * Options for `askAgent`. Only used by tests so they can inject a custom
 * `generateText` (avoiding a real OpenAI call). The public/CLI path uses the
 * default, which calls the real `generateText` from `ai`.
 */
export interface AskAgentOptions {
  /**
   * Override the `generateText` function. Tests pass a mock; production uses
   * the imported one. Keeping this as an option (rather than a `vi.mock` of
   * the `ai` package) avoids forcing the agent module's only consumer — the
   * CLI — through any test machinery.
   */
  generateTextFn?: typeof generateText;
  /** Override the model id. Defaults to `gpt-4o`. */
  modelId?: string;
  /**
   * Optional callback fired after each `generateText` step completes (across
   * both passes). The REPL (Step 9) and the smoke script (Step 8 §4) use this
   * to stream the tool-call trace; production callers can leave it undefined.
   * Receives the tool name plus the input arguments the model passed.
   */
  onToolCall?: (call: { toolName: string; input: unknown }) => void;
}

/**
 * Ask the agent a question. Returns a schema-valid `AgentAnswer` plus the
 * tool-call trace and the raw final text. See module header for the full
 * contract.
 */
export async function askAgent(
  query: string,
  opts: AskAgentOptions = {},
): Promise<AskAgentResult> {
  const gen = opts.generateTextFn ?? generateText;
  const modelId = opts.modelId ?? DEFAULT_MODEL_ID;

  /**
   * Build the `onStepFinish` callback only when the caller asked for one.
   * When present, fan tool-call notifications out as soon as each step ends
   * so the REPL can stream the trace; when absent we leave the option
   * `undefined` so the SDK skips the callback wiring entirely.
   */
  const buildOnStepFinish = ():
    | ((step: { toolCalls?: Array<{ toolName: string; input?: unknown }> }) => void)
    | undefined => {
    if (!opts.onToolCall) return undefined;
    const cb = opts.onToolCall;
    return (step) => {
      if (!Array.isArray(step.toolCalls)) return;
      for (const c of step.toolCalls) {
        if (c && typeof c.toolName === 'string') {
          cb({ toolName: c.toolName, input: c.input });
        }
      }
    };
  };

  // --- Pass 1: normal agent loop -----------------------------------------
  const firstResult = await gen({
    model: openai(modelId),
    system: SYSTEM_PROMPT,
    tools,
    stopWhen: stepCountIs(MAX_STEPS),
    prompt: query,
    // `onStepFinish` is typed as a callback over `StepResult<TOOLS>`; the SDK
    // accepts a shape-loose callback at runtime, so the cast is safe and
    // lets the agent module stay decoupled from the full `StepResult` type.
    // Cast through `unknown` because `onStepFinish` is typed against the
    // concrete `tools` set; we keep our local callback shape-loose so the
    // SDK's strict TOOLS-inference doesn't leak into this module.
    onStepFinish: buildOnStepFinish() as unknown as undefined,
  });

  const firstToolCalls = extractToolCallNames(firstResult);
  const firstText = typeof firstResult.text === 'string' ? firstResult.text : '';
  const firstParsed = tryParseAgentAnswer(firstText);

  if (firstParsed) {
    return { answer: firstParsed, toolCalls: firstToolCalls, rawText: firstText };
  }

  // --- Pass 2: schema-repair retry ---------------------------------------
  // Single retry per plan §4 step 8 sub-step 3. The follow-up instruction
  // names every required field and emphasizes "ONLY a JSON object" — that's
  // what makes the model drop fences/narration most often.
  const retryPrompt =
    `Your previous response did not match AgentAnswerSchema. ` +
    `Return ONLY a JSON object (no markdown, no fences, no commentary) with ` +
    `these fields:\n` +
    `  answer (string)\n` +
    `  confidence ("high" | "medium" | "low")\n` +
    `  grounded_in_context (boolean)\n` +
    `  data_caveats (string[])\n` +
    `  sources (Array<{ type: "csv_row" | "pdf_chunk"; reference: string }>)\n` +
    `\nThe original question was:\n${query}\n` +
    `\nYour prior reply (which did not parse) was:\n${firstText}\n` +
    `\nReturn the corrected JSON now.`;

  const retryResult = await gen({
    model: openai(modelId),
    system: SYSTEM_PROMPT,
    tools,
    stopWhen: stepCountIs(MAX_STEPS),
    prompt: retryPrompt,
    // Cast through `unknown` because `onStepFinish` is typed against the
    // concrete `tools` set; we keep our local callback shape-loose so the
    // SDK's strict TOOLS-inference doesn't leak into this module.
    onStepFinish: buildOnStepFinish() as unknown as undefined,
  });

  const retryToolCalls = extractToolCallNames(retryResult);
  const retryText = typeof retryResult.text === 'string' ? retryResult.text : '';
  const retryParsed = tryParseAgentAnswer(retryText);

  const allToolCalls = [...firstToolCalls, ...retryToolCalls];

  if (retryParsed) {
    return { answer: retryParsed, toolCalls: allToolCalls, rawText: retryText };
  }

  // --- Fallback: low-confidence skeleton ---------------------------------
  // Even retry failed. Surface the raw first-pass text (which is the model's
  // intended answer in human-readable form) inside the schema skeleton.
  const fallbackRaw = retryText !== '' ? retryText : firstText;
  return {
    answer: buildFallbackAnswer(fallbackRaw),
    toolCalls: allToolCalls,
    rawText: fallbackRaw,
  };
}
