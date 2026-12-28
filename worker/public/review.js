// Turns an answer into a short review: an abstract, numbered sections, and highlighted titles.

/** A bold opening longer than this is a sentence, not a title. */
const TITLE = 80;
const words = (nodes) => nodes.map((n) => n.value ?? words(n.inline ?? [])).join("");

/** The first paper that a point cites, in its own words or else in the blocks below them. */
function firstCited(nodes) {
  for (const node of nodes) {
    const id = node.type === "cite" ? node.ids[0] : firstCited(node.inline ?? node.blocks ?? node.items?.flat() ?? []);
    if (id) return id;
  }
  return null;
}

/** Marks the bold title that opens a point, such as "LLM-as-a-judge:", as { type: "claim" }, in the colour of
 *  the first paper that the point cites. The rest of the point stays plain. */
export function titled(inline, below = []) {
  const at = inline.findIndex((n) => n.type !== "text" || n.value.trim());
  const id = firstCited([...inline, ...below]);
  if (!id || inline[at]?.type !== "strong" || words([inline[at]]).length > TITLE) return inline;
  return inline.with(at, { type: "claim", id, inline: [inline[at]] });
}

/** A paragraph in front of other blocks sums the answer up, so it becomes the abstract. The page numbers the
 *  sections, so numbers that the answer gave them go. */
export function review(blocks) {
  // The largest headings become the sections, whichever level the answer gave them.
  const top = Math.min(...blocks.filter((b) => b.type === "heading").map((b) => b.level));
  const walk = (block) => {
    if (block.type === "paragraph") return { ...block, inline: titled(block.inline) };
    if (block.type === "quote") return { ...block, blocks: block.blocks.map(walk) };
    if (block.type === "list") return { ...block, items: block.items.map(([first, ...below]) =>
      (first?.type === "paragraph" ? [{ ...first, inline: titled(first.inline, below) }, ...below.map(walk)] : [first, ...below].filter(Boolean).map(walk))) };
    if (block.type === "heading" && block.inline[0]?.type === "text") {
      const [first, ...rest] = block.inline;
      return { ...block, level: block.level - top + 2, inline: [{ ...first, value: first.value.replace(/^\d{1,2}[.)]?\s+(?=\S)/, "") }, ...rest] };
    }
    return block;
  };
  const [first, ...rest] = blocks.map(walk);
  return first?.type === "paragraph" && rest.length ? [{ ...first, type: "lead" }, ...rest] : first ? [first, ...rest] : [];
}
