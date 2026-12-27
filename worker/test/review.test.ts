import { describe, expect, it } from "vitest";
import { parse } from "../public/markdown.js";
import { review } from "../public/review.js";

const flat = (nodes: any[]): string => nodes.map((n) => (n.type === "cite" ? `[${n.ids}]` : n.type === "claim" ? `{${n.id}:${flat(n.inline)}}` : n.value ?? flat(n.inline))).join("");
const marked = (markdown: string) => flat((review(parse(markdown))[0] as any).inline);

describe("claims", () => {
  it("covers the sentence in front of a citation, not the one before it", () => {
    expect(marked("Two papers do. Castle et al. (2026) pool **outputs** [1]. Another scores tokens [2].")).toBe(
      "Two papers do. {1:Castle et al. (2026) pool outputs} [1]. {2:Another scores tokens} [2].");
  });

  it("splits a sentence with several citations and takes a run as one", () => {
    expect(marked("It cuts cost [3], and latency [4][5] too.")).toBe("{3:It cuts cost} [3], {4:and latency} [4][5] too.");
  });

  it("works when the citation follows the full stop, and leaves uncited text alone", () => {
    expect(marked("Agents verify answers. [5] More work is needed.")).toBe("{5:Agents verify answers.} [5] More work is needed.");
    expect(marked("Nothing is cited here. Really.")).toBe("Nothing is cited here. Really.");
  });
});

describe("the review", () => {
  it("turns an opening paragraph into the abstract only when more follows", () => {
    expect(review(parse("Summary.\n\n## A\nText.")).map((b: any) => b.type)).toEqual(["lead", "heading", "paragraph"]);
    expect(review(parse("Only this.")).map((b: any) => b.type)).toEqual(["paragraph"]);
    expect(review([])).toEqual([]);
  });

  it("drops the answer's own section numbers and makes its largest headings the sections", () => {
    expect(review(parse("### 1. Detect\nText.\n#### Detail")).filter((b: any) => b.type === "heading").map((b: any) => [b.level, flat(b.inline)])).toEqual([[2, "Detect"], [3, "Detail"]]);
    expect(flat((review(parse("## 2026 papers")) as any)[0].inline)).toBe("2026 papers");
  });

  it("marks claims inside lists", () => {
    const [list]: any = review(parse("- **HAT-RAG:** uses agents [5]"));
    expect(flat(list.items[0][0].inline)).toBe("{5:HAT-RAG: uses agents} [5]");
  });
});
