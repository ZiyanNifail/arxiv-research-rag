import { describe, expect, it } from "vitest";
import { parse } from "../public/markdown.js";
import { review } from "../public/review.js";

const flat = (nodes: any[]): string => nodes.map((n) => (n.type === "cite" ? `[${n.ids}]` : n.type === "claim" ? `{${n.id}:${flat(n.inline)}}` : n.value ?? flat(n.inline))).join("");
const marked = (markdown: string) => flat((review(parse(markdown))[0] as any).inline);

describe("titles", () => {
  it("marks only the bold title of a point, in the colour of the first paper it cites", () => {
    expect(marked("**LLM-as-a-judge**: scores agree [2]. Others differ [4].")).toBe("{2:LLM-as-a-judge}: scores agree [2]. Others differ [4].");
  });

  it("leaves everything else plain", () => {
    for (const text of ["Castle et al. pool outputs [1].", "They pool **outputs** well [1].", "**A title**: without a paper."]) {
      expect(marked(text)).toBe(text.replaceAll("**", ""));
    }
    const sentence = "This whole sentence is bold, and it goes on for far too long to be the title of anything";
    expect(marked(`**${sentence}** [1].`)).toBe(`${sentence} [1].`);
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

  it("marks titles inside lists, also when only the points below cite a paper", () => {
    const [list]: any = review(parse("- **HAT-RAG:** uses agents [5]\n- **Judges**\n  - **Panels:** agree [3]"));
    expect(list.items.map((item: any) => flat(item[0].inline))).toEqual(["{5:HAT-RAG:} uses agents [5]", "{3:Judges}"]);
    expect(flat(list.items[1][1].items[0][0].inline)).toBe("{3:Panels:} agree [3]");
  });
});
