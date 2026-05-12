/**
 * Agent loop tests (brief §Agent Loop + plan §4 step 8 sub-step 5).
 *
 * What this proves:
 *   - Happy path: when the (mocked) `generateText` returns schema-valid JSON,
 *     `askAgent` parses it cleanly, returns a single result, and the
 *     tool-call trace mirrors the steps array.
 *   - Code-fence tolerance: a model that wraps its JSON in a ```json fence is
 *     parsed without a retry.
 *   - Retry path: when the first response is invalid JSON, `askAgent` makes
 *     one more call. If the second response is schema-valid, that's what's
 *     returned. The tool-call trace concatenates calls from both passes.
 *   - Fallback path: when both passes fail, the returned `AgentAnswer` is the
 *     low-confidence skeleton, never throws.
 *
 * We mock `generateText` by injecting a fake via the public `generateTextFn`
 * option of `askAgent`. That keeps the test surface small (no `vi.mock` of
 * the entire `ai` package needed) and means the test exercises the same
 * code path that production uses, just with a different `gen` function.
 */
import { describe, expect, it, vi } from 'vitest';
import { askAgent } from '../src/agent/agent.js';
import { AgentAnswerSchema, type AgentAnswer } from '../src/types.js';

/**
 * Shape of a single mocked step. Mirrors the relevant subset of
 * `StepResult.toolCalls` from `ai/dist/index.d.ts`: the agent only reads
 * `toolName` off each entry.
 */
interface FakeStep {
  toolCalls: Array<{ toolName: string }>;
}

/** Shape of a single mocked `generateText` return value. */
interface FakeResult {
  text: string;
  steps: FakeStep[];
}

/**
 * Build a fake `generateText` that returns the supplied results in order.
 * Each call shifts one off the queue. If the queue is empty the test fails
 * loudly via `expect.fail` — we don't want silent misuse.
 */
function fakeGenerateText(queue: FakeResult[]): (args: unknown) => Promise<FakeResult> {
  return async (_args: unknown): Promise<FakeResult> => {
    if (queue.length === 0) {
      throw new Error('fakeGenerateText: queue exhausted (extra generateText call)');
    }
    const next = queue.shift();
    if (!next) {
      // Defensive — TS narrowing under noUncheckedIndexedAccess.
      throw new Error('fakeGenerateText: queue.shift returned undefined');
    }
    return next;
  };
}

/** Example valid AgentAnswer used across the tests. */
const VALID_ANSWER: AgentAnswer = {
  answer: 'The top item is XYZ.',
  confidence: 'medium',
  grounded_in_context: true,
  data_caveats: ['Engineer estimate unavailable for sample rows'],
  sources: [{ type: 'csv_row', reference: 'PROJ1::ITEM_NO_1' }],
};

describe('askAgent', () => {
  it('parses a valid AgentAnswer on the first try and reports the tool-call trace', async () => {
    const fake = fakeGenerateText([
      {
        text: JSON.stringify(VALID_ANSWER),
        steps: [
          { toolCalls: [{ toolName: 'analyzeBidItems' }] },
          { toolCalls: [{ toolName: 'searchDocuments' }] },
        ],
      },
    ]);

    const result = await askAgent('top items?', {
      generateTextFn: fake as unknown as Parameters<typeof askAgent>[1] extends infer T
        ? T extends { generateTextFn?: infer F }
          ? F
          : never
        : never,
    });

    expect(result.answer).toEqual(VALID_ANSWER);
    expect(result.toolCalls).toEqual(['analyzeBidItems', 'searchDocuments']);
    expect(result.rawText).toBe(JSON.stringify(VALID_ANSWER));
    expect(AgentAnswerSchema.safeParse(result.answer).success).toBe(true);
  });

  it('strips a ```json fence and parses the answer without a retry', async () => {
    // Track call count to assert no retry happened.
    const calls = vi.fn(async (_args: unknown): Promise<FakeResult> => ({
      text: '```json\n' + JSON.stringify(VALID_ANSWER) + '\n```',
      steps: [{ toolCalls: [{ toolName: 'analyzeBidItems' }] }],
    }));

    const result = await askAgent('top items?', {
      generateTextFn: calls as unknown as Parameters<typeof askAgent>[1] extends infer T
        ? T extends { generateTextFn?: infer F }
          ? F
          : never
        : never,
    });

    expect(calls).toHaveBeenCalledTimes(1);
    expect(result.answer).toEqual(VALID_ANSWER);
    expect(result.toolCalls).toEqual(['analyzeBidItems']);
  });

  it('retries once when the first response is invalid JSON, returns the retry result', async () => {
    const fake = fakeGenerateText([
      // First pass: not JSON at all.
      {
        text: 'Here is the answer in prose, no JSON involved.',
        steps: [{ toolCalls: [{ toolName: 'searchDocuments' }] }],
      },
      // Second pass: schema-valid JSON.
      {
        text: JSON.stringify(VALID_ANSWER),
        steps: [{ toolCalls: [{ toolName: 'analyzeBidItems' }] }],
      },
    ]);

    const result = await askAgent('top items?', {
      generateTextFn: fake as unknown as Parameters<typeof askAgent>[1] extends infer T
        ? T extends { generateTextFn?: infer F }
          ? F
          : never
        : never,
    });

    expect(result.answer).toEqual(VALID_ANSWER);
    // Tool calls from BOTH passes, in invocation order.
    expect(result.toolCalls).toEqual(['searchDocuments', 'analyzeBidItems']);
    expect(AgentAnswerSchema.safeParse(result.answer).success).toBe(true);
  });

  it('retries when the first response is JSON but does not match AgentAnswerSchema', async () => {
    const fake = fakeGenerateText([
      // Valid JSON but missing required fields.
      {
        text: JSON.stringify({ answer: 'incomplete' }),
        steps: [{ toolCalls: [] }],
      },
      {
        text: JSON.stringify(VALID_ANSWER),
        steps: [{ toolCalls: [{ toolName: 'analyzeBidItems' }] }],
      },
    ]);

    const result = await askAgent('top items?', {
      generateTextFn: fake as unknown as Parameters<typeof askAgent>[1] extends infer T
        ? T extends { generateTextFn?: infer F }
          ? F
          : never
        : never,
    });

    expect(result.answer).toEqual(VALID_ANSWER);
    expect(result.toolCalls).toEqual(['analyzeBidItems']);
  });

  it('falls back to a low-confidence skeleton when both passes fail to parse', async () => {
    const fake = fakeGenerateText([
      {
        text: 'first prose answer, not JSON',
        steps: [{ toolCalls: [{ toolName: 'searchDocuments' }] }],
      },
      {
        text: 'still not JSON',
        steps: [{ toolCalls: [] }],
      },
    ]);

    const result = await askAgent('thin question', {
      generateTextFn: fake as unknown as Parameters<typeof askAgent>[1] extends infer T
        ? T extends { generateTextFn?: infer F }
          ? F
          : never
        : never,
    });

    expect(result.answer.confidence).toBe('low');
    expect(result.answer.grounded_in_context).toBe(false);
    expect(result.answer.data_caveats).toEqual([
      'Schema parse failure — raw model output returned',
    ]);
    expect(result.answer.sources).toEqual([]);
    // The fallback `answer` should be the last raw text we got.
    expect(result.answer.answer).toBe('still not JSON');
    expect(AgentAnswerSchema.safeParse(result.answer).success).toBe(true);
  });
});
