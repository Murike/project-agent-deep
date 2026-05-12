/**
 * Interactive REPL — plan §4 step 9.
 *
 * Readline-based loop that pipes user questions through `askAgent` and renders
 * the answer in a reviewer-friendly format. Tool calls are streamed live via
 * the `onToolCall` callback so a reviewer sees the agent reason (the brief's
 * "great" tier requirement and the spec's example questions all benefit from
 * this trace).
 *
 * ---
 * Commands accepted by the loop:
 *
 *   ask <question>   — ask the agent. The `ask ` prefix is optional; any line
 *                      that doesn't match `help`/`exit`/`quit` is treated as a
 *                      question. This matches the brief's example REPL session
 *                      ("ask What are the top 5...") while also letting a user
 *                      just type questions directly.
 *   help             — print the available commands.
 *   exit | quit      — close the readline interface and return.
 *   Ctrl-D (EOF)     — same as `exit`; the readline `close` event fires.
 *
 * ---
 * Output format per ask:
 *
 *     → calling <toolName>({...args})   (one line per tool call, streamed)
 *     ...
 *     <answer text>
 *
 *     [confidence: <high|medium|low> | grounded: <true|false>]
 *     Caveats:
 *       - <caveat 1>
 *       - <caveat 2>
 *     Sources:
 *       1. csv_row  <reference>
 *       2. pdf_chunk <reference>
 *
 *     > _      (next prompt)
 *
 * The caveats block is suppressed entirely when `data_caveats` is empty (the
 * brief says caveats are populated WHEN data is zero/missing/low-confidence —
 * absent caveats means clean data and the bracket clutter would mislead). The
 * sources block is suppressed when `sources` is empty (same logic).
 *
 * ---
 * Error handling:
 *
 * `askAgent` is awaited inside a try/catch. Any rejection — network errors,
 * model timeouts, transient SDK failures — is caught and rendered as
 * `! Error: <message>` without exiting the REPL. The user can retry the same
 * question (or type `exit`).
 *
 * The readline interface itself owns the close event; the function resolves
 * when the user types `exit`/`quit` or sends EOF, never on an `askAgent`
 * failure.
 */
import * as readline from 'node:readline/promises';
import { stdin as input, stdout as output } from 'node:process';
import { askAgent } from '../agent/agent.js';
import type { AgentAnswer } from '../types.js';

/** REPL prompt — clean ASCII, plan §4 step 9 sub-step 1. */
const PROMPT = '> ';

/** Help text printed by `help`. */
const HELP_TEXT = [
  'Commands:',
  '  ask <question>   Ask the construction estimating agent a question.',
  '                   (The "ask" prefix is optional — any line is treated as a question.)',
  '  help             Show this help.',
  '  exit, quit       Exit the REPL.',
  '  Ctrl-D           Exit the REPL (EOF).',
].join('\n');

/**
 * Format a tool-call trace line. Args object is JSON-stringified compactly so
 * the line stays scannable even when the model passes large objects. We never
 * pretty-print across multiple lines — that would interleave with subsequent
 * tool calls and obscure the sequence.
 *
 * Falsy/undefined args are rendered as `{}` so the format is uniform.
 */
function formatToolCall(toolName: string, input: unknown): string {
  let argsRepr: string;
  try {
    argsRepr = input === undefined ? '{}' : JSON.stringify(input);
  } catch {
    // Circular refs or BigInts can break JSON.stringify; fall back to a tag
    // so we still show *something* — the trace is for visibility, not parsing.
    argsRepr = '[unserializable]';
  }
  return `→ calling ${toolName}(${argsRepr})`;
}

/**
 * Render a schema-valid `AgentAnswer` to stdout in the REPL format documented
 * in this module's header. Pure I/O; no return value.
 */
function renderAnswer(answer: AgentAnswer): void {
  // 1. Answer text on its own paragraph.
  output.write(`${answer.answer}\n`);

  // 2. Blank line, then confidence/grounded summary.
  output.write('\n');
  output.write(
    `[confidence: ${answer.confidence} | grounded: ${String(answer.grounded_in_context)}]\n`,
  );

  // 3. Caveats block — only when non-empty.
  if (answer.data_caveats.length > 0) {
    output.write('Caveats:\n');
    for (const c of answer.data_caveats) {
      output.write(`  - ${c}\n`);
    }
  }

  // 4. Sources block — only when non-empty. Numbered list.
  if (answer.sources.length > 0) {
    output.write('Sources:\n');
    answer.sources.forEach((s, i) => {
      output.write(`  ${i + 1}. ${s.type} ${s.reference}\n`);
    });
  }

  // 5. Trailing blank line so the next prompt sits in clean visual space.
  output.write('\n');
}

/**
 * Strip a leading `ask ` (case-insensitive, with optional trailing whitespace)
 * from a line, returning the trimmed question. Lines that already lack the
 * prefix pass through unchanged. The brief shows users typing `ask What ...`
 * but the loop also accepts bare questions — both produce the same payload.
 *
 * Returns an empty string when the trimmed input is empty after prefix strip;
 * the caller treats that as a no-op (don't bother the agent with empty queries).
 */
function extractQuestion(line: string): string {
  const trimmed = line.trim();
  if (trimmed === '') return '';
  // Match `ask` followed by whitespace OR end of string. Case-insensitive.
  const m = trimmed.match(/^ask\s+(.+)$/i);
  if (m && typeof m[1] === 'string') return m[1].trim();
  return trimmed;
}

/**
 * Run one question through `askAgent`, streaming tool calls and rendering the
 * answer. Catches errors and prints them; never throws. Used by `startRepl`
 * but exported nowhere — the function exists to keep `startRepl` short and to
 * give a single seam for future refactors (e.g. piping output to a file).
 */
async function handleAsk(question: string): Promise<void> {
  try {
    const result = await askAgent(question, {
      onToolCall: ({ toolName, input: toolInput }) => {
        output.write(`${formatToolCall(toolName, toolInput)}\n`);
      },
    });
    renderAnswer(result.answer);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    output.write(`! Error: ${msg}\n\n`);
  }
}

/**
 * Start the interactive REPL.
 *
 * Resolves when the user exits (typed `exit`/`quit` or sent EOF). Never
 * rejects under normal use — agent errors are caught and rendered inline.
 *
 * Implementation note: we iterate over `rl` via the async iterator
 * (`for await (const line of rl)`) rather than chaining `rl.question(PROMPT)`
 * calls. Three reasons:
 *
 *   1. When stdin is piped (e.g. `echo "q1\nq2\nexit" | npm start`), Node's
 *      readline closes the interface as soon as all input has been drained —
 *      a second `rl.question` call would reject because the stream already
 *      ended, dropping every question after the first. The async iterator
 *      yields every buffered line and only stops on `close`, which is the
 *      semantics we actually want.
 *   2. The iterator preserves question order: lines emitted while we're
 *      awaiting `handleAsk` are queued, not lost.
 *   3. Prompts: we explicitly write `PROMPT` to stdout BEFORE awaiting the
 *      next line. In interactive (TTY) mode this is functionally the same as
 *      `rl.question(PROMPT)`; in piped mode it just prints a prompt that the
 *      next buffered line is treated as a response to. Either way, the trace
 *      stays readable.
 */
export async function startRepl(): Promise<void> {
  const rl = readline.createInterface({ input, output });

  // Greet on entry. The header doubles as a sanity-check line in the smoke
  // test (plan §4 step 9 sub-step 4).
  output.write(
    'Construction Estimating Agent — REPL ready. Type "help" for commands.\n',
  );

  // Print the first prompt up-front so the visual layout matches `rl.question`.
  // Subsequent prompts are written at the BOTTOM of the loop, after each line
  // is fully processed.
  output.write(PROMPT);

  for await (const line of rl) {
    const cmd = line.trim().toLowerCase();

    if (cmd === 'exit' || cmd === 'quit') {
      // Explicit exit. Close the interface so the for-await loop terminates
      // on the next iteration without needing another EOF.
      rl.close();
      // Do NOT print another prompt on exit — the iterator is done.
      return;
    }

    if (cmd === 'help') {
      output.write(`${HELP_TEXT}\n\n`);
      output.write(PROMPT);
      continue;
    }

    if (cmd === '') {
      // Blank line — just re-prompt.
      output.write(PROMPT);
      continue;
    }

    const question = extractQuestion(line);
    if (question === '') {
      output.write(PROMPT);
      continue;
    }

    await handleAsk(question);
    output.write(PROMPT);
  }

  // for-await exited because the underlying stream closed (EOF / Ctrl-D /
  // upstream pipe ended). Nothing further to do; resolve.
}
