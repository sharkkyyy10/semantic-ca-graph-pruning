import { describe, expect, it } from "vitest";
import { LruCache } from "./lru";

describe("LruCache acceptance", () => {
  it("stores and returns values", () => {
    const c = new LruCache<string, number>(3);
    c.set("a", 1);
    expect(c.get("a")).toBe(1);
    expect(c.get("missing")).toBeUndefined();
    expect(c.size).toBe(1);
  });

  it("evicts the least recently used entry when over maxEntries", () => {
    const c = new LruCache<string, number>(2);
    c.set("a", 1);
    c.set("b", 2);
    c.get("a");
    c.set("c", 3);
    expect(c.has("b")).toBe(false);
    expect(c.keys()).toEqual(["a", "c"]);
  });

  it("has() does not change recency but get() does", () => {
    const c = new LruCache<string, number>(2);
    c.set("a", 1);
    c.set("b", 2);
    expect(c.has("a")).toBe(true);
    c.set("c", 3);
    expect(c.keys()).toEqual(["b", "c"]);
  });

  it("set() on an existing key replaces the value and marks it most recent", () => {
    const c = new LruCache<string, number>(2);
    c.set("a", 1);
    c.set("b", 2);
    c.set("a", 10);
    c.set("c", 3);
    expect(c.get("a")).toBe(10);
    expect(c.has("b")).toBe(false);
    expect(c.size).toBe(2);
  });

  it("tracks bytes and evicts to stay within maxBytes", () => {
    const c = new LruCache<string, Uint8Array>(100, 10, (v) => v.byteLength);
    c.set("a", new Uint8Array(4));
    c.set("b", new Uint8Array(4));
    expect(c.bytes).toBe(8);
    c.set("c", new Uint8Array(4));
    expect(c.keys()).toEqual(["b", "c"]);
    expect(c.bytes).toBe(8);
    c.set("b", new Uint8Array(1));
    expect(c.bytes).toBe(5);
  });

  it("does not store a single value larger than maxBytes", () => {
    const c = new LruCache<string, Uint8Array>(100, 10, (v) => v.byteLength);
    c.set("a", new Uint8Array(3));
    c.set("huge", new Uint8Array(11));
    expect(c.has("huge")).toBe(false);
    expect(c.keys()).toEqual(["a"]);
    expect(c.bytes).toBe(3);
  });

  it("delete() and clear() keep size and bytes consistent", () => {
    const c = new LruCache<number, Uint8Array>(5, 100, (v) => v.byteLength);
    c.set(1, new Uint8Array(2));
    c.set(2, new Uint8Array(3));
    expect(c.delete(1)).toBe(true);
    expect(c.delete(1)).toBe(false);
    expect(c.size).toBe(1);
    expect(c.bytes).toBe(3);
    c.clear();
    expect(c.size).toBe(0);
    expect(c.bytes).toBe(0);
    expect(c.keys()).toEqual([]);
  });

  it("rejects a non-positive maxEntries", () => {
    expect(() => new LruCache<string, number>(0)).toThrow(RangeError);
  });
});
