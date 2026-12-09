import { describe, expect, it } from "vitest";
import { LruCache } from "./lru";

describe("LruCache unit tests", () => {
  it("rejects non-positive maxEntries", () => {
    expect(() => new LruCache<string, number>(0)).toThrow(RangeError);
    expect(() => new LruCache<string, number>(-1)).toThrow(RangeError);
  });

  it("rejects negative maxBytes", () => {
    expect(() => new LruCache<string, number>(10, -1)).toThrow(RangeError);
  });

  it("stores and retrieves values", () => {
    const c = new LruCache<string, number>(10);
    c.set("a", 1);
    expect(c.get("a")).toBe(1);
    expect(c.get("missing")).toBeUndefined();
  });

  it("evicts least recently used when over maxEntries", () => {
    const c = new LruCache<string, number>(2);
    c.set("a", 1);
    c.set("b", 2);
    c.get("a");
    c.set("c", 3);
    expect(c.has("b")).toBe(false);
    expect(c.keys()).toEqual(["a", "c"]);
  });

  it("has() does not change recency", () => {
    const c = new LruCache<string, number>(2);
    c.set("a", 1);
    c.set("b", 2);
    expect(c.has("a")).toBe(true);
    c.set("c", 3);
    expect(c.keys()).toEqual(["b", "c"]);
  });

  it("set() on existing key replaces and updates recency", () => {
    const c = new LruCache<string, number>(2);
    c.set("a", 1);
    c.set("b", 2);
    c.set("a", 10);
    c.set("c", 3);
    expect(c.get("a")).toBe(10);
    expect(c.has("b")).toBe(false);
    expect(c.size).toBe(2);
  });

  it("tracks bytes and evicts based on maxBytes", () => {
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

  it("does not store value larger than maxBytes", () => {
    const c = new LruCache<string, Uint8Array>(100, 10, (v) => v.byteLength);
    c.set("a", new Uint8Array(3));
    c.set("huge", new Uint8Array(11));
    expect(c.has("huge")).toBe(false);
    expect(c.keys()).toEqual(["a"]);
    expect(c.bytes).toBe(3);
  });

  it("delete() returns correct boolean", () => {
    const c = new LruCache<number, Uint8Array>(5, 100, (v) => v.byteLength);
    c.set(1, new Uint8Array(2));
    c.set(2, new Uint8Array(3));
    expect(c.delete(1)).toBe(true);
    expect(c.delete(1)).toBe(false);
    expect(c.size).toBe(1);
    expect(c.bytes).toBe(3);
  });

  it("clear() resets state", () => {
    const c = new LruCache<string, number>(2);
    c.set("a", 1);
    c.set("b", 2);
    c.clear();
    expect(c.size).toBe(0);
    expect(c.bytes).toBe(0);
    expect(c.keys()).toEqual([]);
  });

  it("keys() returns least to most recently used", () => {
    const c = new LruCache<string, number>(3);
    c.set("x", 1);
    c.set("y", 2);
    c.set("z", 3);
    c.get("y");
    expect(c.keys()).toEqual(["x", "z", "y"]);
  });

  it("handles default sizeOf correctly", () => {
    const c = new LruCache<string, number>(2);
    c.set("a", 1);
    c.set("b", 2);
    expect(c.bytes).toBe(0);
  });

  it("handles maxBytes as Number.POSITIVE_INFINITY", () => {
    const c = new LruCache<string, number>(2, Number.POSITIVE_INFINITY, (v) => v);
    c.set("a", 1e12);
    c.set("b", 2e12);
    expect(c.size).toBe(2);
    expect(c.bytes).toBe(3e12);
    c.set("c", 3);
    expect(c.keys()).toEqual(["b", "c"]);
  });
});
