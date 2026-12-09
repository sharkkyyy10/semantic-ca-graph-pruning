import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { mixedCut } from "../cut";
import { KgtArchive, KgtError } from "./reader";
import { fileFetcher } from "./testing";

const path = join(__dirname, "../../public/data/hierarchy.kgt");

describe("time-travel reads", () => {
  it("opens every version listed in the newest meta, sharing one block cache", async () => {
    const { fetcher } = fileFetcher(path);
    const archive = new KgtArchive("/data/hierarchy.kgt", fetcher);
    const latest = await archive.view();
    expect(latest.info.versions.length).toBeGreaterThanOrEqual(2);
    expect(latest.info.versions.at(-1)?.trailer).toBeNull();
    const first = await archive.view(1);
    expect(first.info.version).toBe(1);
    expect(first.info.entities).toBeLessThan(latest.info.entities);
    const cut = (await mixedCut(first, [7], [128])).get(128);
    expect(cut?.tokens).toBeLessThanOrEqual(128);
    await expect(archive.view(99)).rejects.toBeInstanceOf(KgtError);
  });

  it("rejects a tampered block of an old version", async () => {
    const clean = fileFetcher(path);
    const archive = new KgtArchive("/data/hierarchy.kgt", clean.fetcher);
    const old = await archive.view(1);
    const ref = old.info.top.find((t) => t.b)?.b;
    if (!ref) throw new Error("no bundle");
    const bad = fileFetcher(path, (b) => {
      const c = b.slice();
      c[ref[0] + 7] = (c[ref[0] + 7] ?? 0) ^ 0xff;
      return c;
    });
    const tampered = new KgtArchive("/data/hierarchy.kgt", bad.fetcher);
    const view = await tampered.view(1);
    const top = view.info.top.find((t) => t.b);
    if (!top) throw new Error("no bundle");
    await expect(view.bundle(top)).rejects.toThrow(/failed its hash/);
  });
});
