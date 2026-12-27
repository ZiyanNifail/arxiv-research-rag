// What only PaperPilot's page does: the answer as an annotated paper.
import { citations } from "./markdown.js";
export { review as shape } from "./review.js";

/** "Castle, Li and 4 others": the whole list of a large team would fill the card. */
const team = (authors) => {
  const names = (authors ?? "").split(/,\s*/).filter(Boolean);
  return names.length > 3 ? `${names[0]} and ${names.length - 1} others` : names.join(", ");
};

export const details = (source, { date }) => [
  team(source.authors),
  source.published && `submitted ${date(source.published)}`,
  source.category,
];

let kit;
export function setup(tools) {
  kit = tools;
}

export function meta({ stats }) {
  if (stats.documents) kit.$("question").placeholder = `Ask about ${kit.count(stats.documents)} recent papers`;
  kit.fit();
}

export function asked() {
  kit.$("byline").textContent = "";
}

/** Under the title, what the review was written from. */
export function changed(state, { done }) {
  if (!done) return;
  const used = citations(state.text, state.sources?.length ?? 0);
  const days = state.sources?.filter((s) => used.includes(s.id)).map((s) => s.published).filter(Boolean).sort() ?? [];
  if (!days.length) return;
  const [first, last] = [kit.date(days[0]), kit.date(days.at(-1))];
  kit.$("byline").textContent = used.length === 1 ? `Written from one abstract, ${first}`
    : `Written from ${used.length} abstracts, ${first === last ? first : `${first} to ${last}`}`;
}
