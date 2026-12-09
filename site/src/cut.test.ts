import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { mixedCut, tileKey } from "./cut";
import { KgtArchive } from "./kgt/reader";
import { fileFetcher } from "./kgt/testing";

interface Golden {
  query: number[];
  budget: number;
  tokens: number;
  text: string;
  shown: [number, number][];
  expanded: string[];
  pages: number[];
}

const root = join(__dirname, "..");
const archivePath = join(root, "public/data/hierarchy.kgt");

async function source() {
  const { fetcher, log } = fileFetcher(archivePath);
  const archive = new KgtArchive("/data/hierarchy.kgt", fetcher);
  const view = await archive.view();
  return { view, archive, log };
}
const golden = JSON.parse(readFileSync(join(root, "src/fixtures/cut-golden.json"), "utf8")) as Golden[];

describe("site data", () => {
  it("serves exact copies of the committed result files", () => {
    for (const f of ["mbb.json", "scaling.json", "versions.json"]) {
      const served = readFileSync(join(root, "public/data", f), "utf8");
      expect(served).toBe(readFileSync(join(root, "..", "results", f), "utf8"));
    }
  });
});

describe("mixed cut (TypeScript port)", () => {
  it("reproduces the Python reference cuts exactly", async () => {
    expect(golden.length).toBeGreaterThan(0);
    for (const g of golden) {
      const { view } = await source();
      const ctx = (await mixedCut(view, g.query, [g.budget])).get(g.budget);
      expect(ctx).toBeDefined();
      if (!ctx) continue;
      expect(ctx.shown.map((t) => [t.l, t.c])).toEqual(g.shown);
      expect(ctx.text).toBe(g.text);
      expect(ctx.tokens).toBe(g.tokens);
      expect([...ctx.fetched].sort()).toEqual(g.expanded);
    }
  });

  it("issues range requests only for the archive index, the locator page and the bundles it expands", async () => {
    for (const g of golden) {
      const { view, archive } = await source();
      const ctx = (await mixedCut(view, g.query, [g.budget])).get(g.budget);
      const what = archive.log.map((r) => r.what);
      expect(what.slice(0, 3)).toEqual(["header", "trailer", "meta"]);
      const rest = what.slice(3);
      expect(new Set(rest).size).toBe(rest.length);
      expect(rest.filter((w) => w.startsWith("loc:")).sort()).toEqual(g.pages.map((p) => `loc:${p}`).sort());
      expect(rest.filter((w) => !w.startsWith("loc:")).sort()).toEqual(g.expanded);
      expect(ctx?.tokens).toBeLessThanOrEqual(g.budget);
    }
    expect(tileKey(1, 2)).toBe("1:2");
  });

  it("never exceeds the budget and shows the query entity first", async () => {
    const q = [300];
    const budgets = [8, 32, 64, 100, 333, 700];
    const { view } = await source();
    const cuts = await mixedCut(view, q, budgets);
    for (const b of budgets) {
      const c = cuts.get(b);
      expect(c?.tokens).toBeLessThanOrEqual(b);
    }
    const big = cuts.get(700);
    expect(big?.shown[0]?.l).toBe(0);
    expect(big?.shown[0]?.c).toBe(q[0]);
  });
});
