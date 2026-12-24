// Turns an answer into a short review: an abstract, numbered sections, and the words that each citation covers.

/** A full stop after "al", as in "Castle et al. (2026)", ends no sentence. */
const ENDS = /(?<!\bal)[.!?]\s+$/;

/** Marks the words in front of each citation, back to the last sentence or citation, as { type: "claim" }.
 *  A run such as [1][2] takes the colour of its first paper. */
export function claims(inline) {
  const out = [];
  let open = []; // the words since the last sentence ended or the last citation
  const close = () => {
    out.push(...open);
    open = [];
  };
  for (const node of inline) {
    if (node.type === "cite") {
      const words = open;
      open = [];
      // Punctuation and spaces at either end stay unmarked.
      if (words[0]?.type === "text") {
        const [, before, rest] = words[0].value.match(/^([\s,;:.!?)]*)([^]*)$/);
        if (before) out.push({ type: "text", value: before });
        words[0] = { type: "text", value: rest };
      }
      let after = "";
      if (words.at(-1)?.type === "text") {
        const [, kept, space] = words.at(-1).value.match(/^([^]*?)(\s*)$/);
        words[words.length - 1] = { type: "text", value: kept };
        after = space;
      }
      const claim = words.filter((n) => n.type !== "text" || n.value);
      if (claim.length) out.push({ type: "claim", id: node.ids[0], inline: claim });
      if (after) out.push({ type: "text", value: after });
      out.push(node);
      continue;
    }
    if (open.length && open.at(-1).type === "text" && ENDS.test(open.at(-1).value)) close();
    if (node.type === "break") {
      close();
      out.push(node);
      continue;
    }
    if (node.type !== "text") {
      open.push(node);
      continue;
    }
    // Only what follows the last finished sentence can still belong to a citation.
    const last = [...node.value.matchAll(/(?<!\bal)[.!?]\s+(?=[^\p{Ll}\s])/gu)].at(-1);
    if (last) {
      const cut = last.index + last[0].length;
      close();
      out.push({ type: "text", value: node.value.slice(0, cut) });
      open.push({ type: "text", value: node.value.slice(cut) });
    } else open.push({ ...node });
  }
  close();
  return out;
}

/** A paragraph in front of other blocks sums the answer up, so it becomes the abstract. The page numbers the
 *  sections, so numbers that the answer gave them go. */
export function review(blocks) {
  // The largest headings become the sections, whichever level the answer gave them.
  const top = Math.min(...blocks.filter((b) => b.type === "heading").map((b) => b.level));
  const walk = (block) => {
    if (block.type === "paragraph") return { ...block, inline: claims(block.inline) };
    if (block.type === "quote") return { ...block, blocks: block.blocks.map(walk) };
    if (block.type === "list") return { ...block, items: block.items.map((item) => item.map(walk)) };
    if (block.type === "heading" && block.inline[0]?.type === "text") {
      const [first, ...rest] = block.inline;
      return { ...block, level: block.level - top + 2, inline: [{ ...first, value: first.value.replace(/^\d{1,2}[.)]?\s+(?=\S)/, "") }, ...rest] };
    }
    return block;
  };
  const [first, ...rest] = blocks.map(walk);
  return first?.type === "paragraph" && rest.length ? [{ ...first, type: "lead" }, ...rest] : first ? [first, ...rest] : [];
}
