// Papers rarely describe themselves in the words of a question, so the model writes a few more searches.
import { AppError } from "./core/http";
import { chat } from "./core/llm";
import type { Env } from "./core/types";

const PROMPT = "You write search queries for a semantic search over arXiv abstracts. Write 3 short, different queries that together cover the question, in English, one per line. Plain words only: no numbering, quotes or search operators.";
const TIMEOUT_MS = 5_000;

const LABEL = /^(?:[-*•–]\s+|(?:query\s*)?\d+[.):]\s+)+/i;
const WRAPPING = /^["'“”‘’`*]+|["'“”‘’`*]+$/g;
const COMMENTARY = /^(?:here(?:'s| is| are)|sure|certainly|okay|of course|sorry|i(?:'m|'ve|'ll| am| have| can| will|’m)|note:)\b|:$/i;
const OPERATOR = /["“”]|\b(?:AND|OR|NOT)\b|\b\w+:\S|(?:^|\s)[-+]\w/;

/** The usable queries in a reply. Small models add numbers, quotes and remarks whatever they are told. */
export function parseQueries(text: string): string[] {
  const seen = new Set<string>();
  return text.split("\n").map((line) => line.trim().replace(LABEL, "").replace(WRAPPING, "").trim()).filter((line) => {
    const key = line.toLowerCase();
    if (line.length < 3 || line.length > 200 || seen.has(key) || COMMENTARY.test(line) || OPERATOR.test(line)) return false;
    return seen.add(key);
  }).slice(0, 3);
}

/** The question first, then up to three rewrites. Rewriting only helps the search, so if it fails the question
 *  goes alone. A used-up allowance is the exception: the answer would fail for the same reason. */
export async function searchQueries(env: Env, question: string): Promise<string[]> {
  try {
    const { message, finish } = await chat(env, {
      messages: [{ role: "system", content: PROMPT }, { role: "user", content: question }],
      max_completion_tokens: 200,
    }, TIMEOUT_MS);
    const text = finish === "length" ? message.content.slice(0, Math.max(0, message.content.lastIndexOf("\n"))) : message.content;
    return [question, ...parseQueries(text).filter((q) => q.toLowerCase() !== question.toLowerCase())];
  } catch (error) {
    if (error instanceof AppError && error.code === "quota") throw error;
    console.error("query rewriting failed, searching with the question alone", String(error));
    return [question];
  }
}
