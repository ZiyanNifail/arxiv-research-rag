import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { spec } from "../src/index";
import { parseQueries, searchQueries } from "../src/rewrite";
import { userMessage } from "../src/core/prompt";
import { details } from "../public/site.js";
import { ask, ctx, events, fakeAi, fakeEnv, hit, route, unit } from "./helpers";
import { handle } from "../src/core/ask";

const QUESTION = "How are people evaluating RAG systems without human labels?";
const reply = (content: string, finish = "stop") => ({ choices: [{ message: { role: "assistant", content }, finish_reason: finish }] });
const env = (model: () => unknown) => {
  const ai = fakeAi(model);
  return { ai, env: fakeEnv({ AI: ai }) };
};
const paper = hit("2606.24115", {
  content: "Grad Detect | Computation and language (cs.CL)\nWe evaluate on Q&A benchmarks, p < 0.001 in all cases.",
  metadata: {
    title: "Grad Detect", url: "https://arxiv.org/abs/2606.24115", authors: "Aisha Rahman, Wei Chen, Maria Lopez and 2 more",
    published: "2026-06-23", year: "2026", category: "Computation and language (cs.CL)", categories: ["Computation and language (cs.CL)"],
  },
});

beforeEach(() => void vi.spyOn(console, "error").mockImplementation(() => {}));
afterEach(() => vi.restoreAllMocks());

describe("reading the model's search queries", () => {
  it.each([
    ["plain lines", "label-free evaluation of RAG\nsynthetic test questions\n\nLLM judges for retrieval"],
    ["numbers", "1. label-free evaluation of RAG\n2) synthetic test questions\n3: LLM judges for retrieval"],
    ["bullets and quotes", '- "label-free evaluation of RAG"\n* **synthetic test questions**\n• “LLM judges for retrieval”'],
    ["an introduction", "Here are 3 queries:\nlabel-free evaluation of RAG\nsynthetic test questions\nLLM judges for retrieval"],
    ["labels", "Query 1: label-free evaluation of RAG\nQuery 2: synthetic test questions\nQuery 3: LLM judges for retrieval"],
  ])("accepts %s", (_name, text) => {
    expect(parseQueries(text)).toEqual(["label-free evaluation of RAG", "synthetic test questions", "LLM judges for retrieval"]);
  });

  it("keeps numbers and brackets that belong to the query", () => {
    expect(parseQueries("4-bit quantisation of language models\n3.5 billion parameter models\nretrieval-augmented generation (RAG) cost"))
      .toEqual(["4-bit quantisation of language models", "3.5 billion parameter models", "retrieval-augmented generation (RAG) cost"]);
  });

  it("drops commentary, search operators, repeats and lines of a strange length", () => {
    expect(parseQueries([
      "Sure, these should help you find papers.", "I can't help with that.", "ab", "x".repeat(201),
      '"RAG" "evaluation"', "RAG AND evaluation", "site:arxiv.org RAG", "abs:hallucination", "RAG evaluation -survey",
      "judge models", "Judge models",
    ].join("\n"))).toEqual(["judge models"]);
  });

  it("takes at most three", () => {
    expect(parseQueries("query a\nquery b\nquery c\nquery d")).toHaveLength(3);
  });
});

describe("the searches for a question", () => {
  it("are the question itself and the model's queries", async () => {
    const { ai, env: e } = env(() => reply("label-free evaluation\nsynthetic questions"));
    expect(await searchQueries(e, QUESTION)).toEqual([QUESTION, "label-free evaluation", "synthetic questions"]);
    expect(ai.calls).toHaveLength(1);
    expect(ai.calls[0]!.input.max_completion_tokens).toBe(200);
    expect(ai.calls[0]!.input.messages.at(-1)).toEqual({ role: "user", content: QUESTION });
  });

  it("do not repeat the question", async () => {
    expect(await searchQueries(env(() => reply(`${QUESTION.toUpperCase()}\njudge models`)).env, QUESTION)).toEqual([QUESTION, "judge models"]);
  });

  it("leave out a last line that was cut off", async () => {
    expect(await searchQueries(env(() => reply("judge models\nsynthetic que", "length")).env, QUESTION)).toEqual([QUESTION, "judge models"]);
  });

  it.each([
    ["the service fails", () => { throw new Error("3040: capacity exceeded"); }],
    ["the reply is empty", () => reply("")],
    ["the reply is only commentary", () => reply("I'm sorry, I can't help with that.")],
    ["the reply has no message", () => ({})],
  ])("fall back to the question alone when %s", async (_name, model) => {
    expect(await searchQueries(env(model as () => unknown).env, QUESTION)).toEqual([QUESTION]);
  });

  it("stop waiting for a slow model after five seconds", async () => {
    vi.useFakeTimers();
    try {
      const pending = searchQueries(env(() => new Promise(() => {})).env, QUESTION);
      await vi.advanceTimersByTimeAsync(5_000);
      expect(await pending).toEqual([QUESTION]);
    } finally {
      vi.useRealTimers();
    }
  });

  it("report a used-up allowance, because the answer would fail for the same reason", async () => {
    const { env: e } = env(() => { throw new Error("4006: you have used up your daily free allocation of 10,000 neurons"); });
    await expect(searchQueries(e, QUESTION)).rejects.toMatchObject({ code: "quota" });
  });
});

describe("finding papers", () => {
  const found = () => {
    const fetch = route({ "db.test": () => Response.json([paper]) });
    vi.stubGlobal("fetch", fetch);
    return fetch;
  };

  it("embeds every search in one call and sends them to the database together", async () => {
    const fetch = found();
    const { ai, env: e } = env(() => reply("label-free evaluation\nsynthetic questions"));
    const embed = vi.spyOn(ai, "run");
    expect(await spec.retrieve(e, QUESTION, { category: "Information retrieval (cs.IR)" })).toEqual([paper]);
    const embedded = embed.mock.calls.filter(([, input]) => "text" in input);
    expect(embedded.map(([, input]) => input.text)).toEqual([[QUESTION, "label-free evaluation", "synthetic questions"]]);
    expect(fetch.calls).toHaveLength(1);
    expect(fetch.calls[0]!.url).toBe("https://db.test/rest/v1/rpc/arxiv_papers_search");
    const body = (await fetch.calls[0]!.json()) as any;
    expect(body).toMatchObject({ match_count: 8, min_score: 0.4, filter: { category: "Information retrieval (cs.IR)" } });
    expect(body.query_embeddings.map((v: string) => JSON.parse(v))).toEqual([unit(0), unit(1), unit(2)]);
  });

  it("answers with the sources even when no queries could be written", async () => {
    found();
    let calls = 0;
    const ai = fakeAi((input) => {
      if (!input.stream) throw new Error("rewrite failed");
      calls++;
      return `data: {"choices":[{"index":0,"delta":{"content":"ok [1]"},"finish_reason":"stop"}]}\n\n`;
    });
    const got = await events(await handle(spec, ask({ question: QUESTION }), fakeEnv({ AI: ai }), ctx()));
    expect(got[0]).toMatchObject({ type: "sources", sources: [{ id: 1, title: "Grad Detect" }] });
    expect(got.some((e) => e.type === "error")).toBe(false);
    expect(calls).toBe(1);
  });
});

describe("what the reader and the model see", () => {
  it("shows authors, date and category under a source", () => {
    const show = { date: (v: string) => `date:${v}`, count: String };
    expect(details(spec.card(paper), show)).toEqual([
      "Aisha Rahman, Wei Chen, Maria Lopez and 2 more", "submitted date:2026-06-23", "Computation and language (cs.CL)"]);
    expect(details({}, show).filter(Boolean)).toEqual([]);
  });

  it("gives the model authors and date with the abstract", () => {
    const text = userMessage(spec, QUESTION, [paper]);
    expect(text).toContain('title="Grad Detect"');
    expect(text).toContain("Authors: Aisha Rahman, Wei Chen, Maria Lopez and 2 more\nSubmitted: 2026-06-23\nWe evaluate on Q&A benchmarks, p < 0.001 in all cases.");
  });

  it("asks for maths without LaTeX, which the page cannot show", () => {
    expect(spec.persona).toMatch(/plain text or Unicode/);
  });
});
