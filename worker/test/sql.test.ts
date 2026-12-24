import { beforeAll, describe, expect, it } from "vitest";
import type { PGlite } from "@electric-sql/pglite";
import { database, insertChunk, unit } from "./helpers";

const T = "arxiv_papers";
const CL = "Computation and language (cs.CL)";
const IR = "Information retrieval (cs.IR)";
const LG = "Machine learning (cs.LG)";
const STATS = "Machine learning, statistics (stat.ML)";

/** A unit vector with the given parts on the given axes. */
const mix = (parts: Record<number, number>): number[] => {
  const length = Math.hypot(...Object.values(parts));
  return Array.from({ length: 1024 }, (_, i) => (parts[i] ?? 0) / length);
};
const paper = (db: PGlite, id: string, embedding: number[], categories = [CL], published = "2026-11-18") =>
  insertChunk(db, T, `${id}:abstract`, id, `Title ${id} | ${categories.join(", ")}\nAbstract ${id}`,
    { arxiv_id: id, title: `Title ${id}`, url: `https://arxiv.org/abs/${id}`, published, year: published.slice(0, 4), category: categories[0], categories }, embedding);
const search = async (db: PGlite, queries: number[][], over: { count?: number; floor?: number; filter?: object } = {}) =>
  (await db.query<any>(`select * from ${T}_search($1, $2, $3, $4)`,
    [JSON.stringify(queries.map((q) => JSON.stringify(q))), over.count ?? 8, over.floor ?? 0.4, JSON.stringify(over.filter ?? {})])).rows;
const ids = (rows: any[]) => rows.map((r) => r.metadata.arxiv_id);

let db: PGlite;
beforeAll(async () => { db = await database(); }, 60_000);
const clear = () => db.exec(`truncate rag.${T}`);

describe("search with several queries", () => {
  beforeAll(async () => {
    await clear();
    for (let i = 0; i < 6; i++) await paper(db, `p${i}`, unit(i));
    await paper(db, "both", mix({ 0: 0.6, 1: 0.8 }));
  });

  it("finds papers for every query, not only the first", async () => {
    expect(ids(await search(db, [unit(2), unit(3), unit(4)])).sort()).toEqual(["p2", "p3", "p4"]);
  });

  it("returns a paper once, with its best similarity to any query", async () => {
    const rows = (await search(db, [unit(0), unit(1)])).filter((r) => r.metadata.arxiv_id === "both");
    expect(rows).toHaveLength(1);
    expect(rows[0].score).toBeCloseTo(0.8, 2);
    expect(rows[0]).toMatchObject({ id: "both:abstract", content: expect.stringContaining("Abstract both") });
  });

  it("puts the most relevant paper first", async () => {
    expect(ids(await search(db, [mix({ 5: 1, 4: 0.5 })]))[0]).toBe("p5");
  });

  it("leaves out papers below the relevance floor", async () => {
    expect(ids(await search(db, [unit(0)], { floor: 0.4 })).sort()).toEqual(["both", "p0"]);
    expect(ids(await search(db, [unit(0)], { floor: 0.7 }))).toEqual(["p0"]);
    expect(await search(db, [unit(900)])).toEqual([]);
  });

  it("returns nothing for no queries and caps the number of rows", async () => {
    expect(await search(db, [])).toEqual([]);
    expect(await search(db, [unit(0)], { floor: -1, count: 1 })).toHaveLength(1);
    expect((await search(db, [unit(0)], { floor: -1, count: 10_000 })).length).toBeLessThanOrEqual(20);
  });
});

describe("diverse results", () => {
  it("does not let near-duplicates fill the list", async () => {
    await clear();
    // Ten versions of the same idea, a little closer to the question than three different papers.
    for (let i = 0; i < 10; i++) await paper(db, `dup${i}`, mix({ 0: 0.75, 1: 0.65, [100 + i]: 0.05 }));
    for (let i = 0; i < 3; i++) await paper(db, `other${i}`, mix({ 0: 0.7, [10 + i]: 0.714 }));
    const byDistance = (await db.query<any>(
      `select doc_id from rag.${T} order by embedding operator(extensions.<=>) $1::extensions.halfvec limit 4`, [JSON.stringify(unit(0))])).rows;
    expect(byDistance.every((r) => r.doc_id.startsWith("dup"))).toBe(true); // what plain search would show
    const got = ids(await search(db, [unit(0)], { count: 4 }));
    expect(got[0]).toMatch(/^dup/);
    expect(got.slice(1).sort()).toEqual(["other0", "other1", "other2"]);
  });
});

describe("filters and facets", () => {
  beforeAll(async () => {
    await clear();
    await paper(db, "primary", unit(0), [IR]);
    await paper(db, "crosslist", mix({ 0: 1, 1: 1 }), [CL, IR], "2025-12-30");
    await paper(db, "neither", mix({ 0: 1, 2: 1 }), [LG, STATS]);
  });

  it("matches any category of a paper, not only its first", async () => {
    expect(ids(await search(db, [unit(0)], { filter: { category: IR } })).sort()).toEqual(["crosslist", "primary"]);
    expect(ids(await search(db, [unit(0)], { filter: { category: IR, year: "2025" } }))).toEqual(["crosslist"]);
    expect(ids(await search(db, [unit(0)], { filter: { category: "cs.XX" } }))).toEqual([]);
  });

  it("offers exactly the values the filter accepts, most common first", async () => {
    const facets = (await db.query<any>(`select ${T}_facets() f`)).rows[0].f;
    expect(facets.year).toEqual(["2026", "2025"]);
    expect(facets.category[0]).toBe(IR);
    expect([...facets.category].sort()).toEqual([CL, IR, LG, STATS]);
    for (const category of facets.category) {
      expect((await search(db, [unit(0)], { filter: { category } })).length).toBeGreaterThan(0);
    }
  });

  it("summarises the table, also when it is empty", async () => {
    expect((await db.query<any>(`select ${T}_stats() s`)).rows[0].s).toMatchObject({ chunks: 3, documents: 3 });
    await clear();
    expect((await db.query<any>(`select ${T}_facets() f`)).rows[0].f).toEqual({ category: [], year: [] });
    expect((await db.query<any>(`select ${T}_stats() s`)).rows[0].s).toEqual({ chunks: 0, documents: 0, updated_at: null });
    expect(await search(db, [unit(0)])).toEqual([]);
  });
});

describe("access", () => {
  it("lets the public key run the read functions and nothing else, and ingestion write", async () => {
    await clear();
    await paper(db, "a", unit(0));
    const as = async (role: string, sql: string) => {
      await db.exec(`set role ${role}`);
      try { return await db.query<any>(sql); } finally { await db.exec("reset role"); }
    };
    expect((await as("anon", `select ${T}_stats() s`)).rows[0].s.chunks).toBe(1);
    expect((await as("anon", `select ${T}_search('[]')`)).rows).toEqual([]);
    await expect(as("anon", `select * from rag.${T}`)).rejects.toThrow(/permission denied/);
    await expect(as("anon", `delete from rag.${T}`)).rejects.toThrow(/permission denied/);
    await as("rag_ingest", `update rag.${T} set content = 'changed'`);
    expect((await db.query<any>(`select content from rag.${T}`)).rows).toEqual([{ content: "changed" }]);
  });
});
