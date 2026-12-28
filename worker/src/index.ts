import { handle } from "./core/ask";
import { rpc, vectorText } from "./core/db";
import { embedTexts } from "./core/embed";
import type { AppSpec, Env, Hit, Stats } from "./core/types";
import { searchQueries } from "./rewrite";

const TABLE = "arxiv_papers";
const PAPERS = 8;
/** Lowest cosine similarity worth showing. Related bge-m3 pairs score about 0.5 to 0.85, unrelated ones 0.25 to 0.35. */
const RELEVANCE_FLOOR = 0.4;

export const spec: AppSpec = {
  persona: `You are PaperPilot, a research assistant for engineers and analysts. Answer like a short literature review: group related papers, and give each paper's key idea and finding with its first author and year.
You only see abstracts of recent arXiv preprints. If the question needs details from the full papers, say so. Do not claim that your sources are all the work on a topic.
Write maths in plain text or Unicode, such as x < ∞ or O(n log n). Never copy LaTeX commands or dollar signs from a source, because the reader would see the raw code.`,
  filters: ["category", "year"],
  daily: { name: "paperpilot", visitor: 15, site: 80 },
  async retrieve(env, question, filters) {
    const vectors = await embedTexts(env, await searchQueries(env, question));
    // The floor is applied in SQL, so that a paper below it never takes a place in the varied list.
    return rpc<Hit[]>(env, `${TABLE}_search`, {
      query_embeddings: vectors.map(vectorText), match_count: PAPERS, min_score: RELEVANCE_FLOOR, filter: filters,
    });
  },
  card: ({ metadata: m }) => ({ authors: m.authors, published: m.published, category: m.category }),
  context: ({ content, metadata: m }) =>
    `Authors: ${m.authors}\nSubmitted: ${m.published}\n${content.slice(content.indexOf("\n") + 1)}`,
  facets: (env) => rpc<Record<string, string[]>>(env, `${TABLE}_facets`, {}),
  stats: (env) => rpc<Stats>(env, `${TABLE}_stats`, {}),
};

export default {
  fetch: (request, env, ctx) => handle(spec, request, env, ctx),
} satisfies ExportedHandler<Env>;
