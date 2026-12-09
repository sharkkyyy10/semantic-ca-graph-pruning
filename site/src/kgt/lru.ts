/**
 * A least-recently-used cache bounded by entry count and by total size, used by the tile reader so that
 * zooming back and forth never refetches a tile it still holds.
 */
export class LruCache<K, V> {
  private readonly entries = new Map<K, { value: V; size: number }>();
  private total = 0;

  /**
   * @param maxEntries most entries kept (at least 1)
   * @param maxBytes most total size kept, as measured by `sizeOf`
   * @param sizeOf size of one value (defaults to 0, so only the entry count applies)
   */
  constructor(
    private readonly maxEntries: number,
    private readonly maxBytes: number = Number.POSITIVE_INFINITY,
    private readonly sizeOf: (value: V) => number = () => 0,
  ) {
    if (!(maxEntries >= 1)) throw new RangeError("maxEntries must be at least 1");
    if (!(maxBytes >= 0)) throw new RangeError("maxBytes must not be negative");
  }

  /** The value for `key`, which becomes the most recently used entry. */
  get(key: K): V | undefined {
    const hit = this.entries.get(key);
    if (!hit) return undefined;
    this.entries.delete(key);
    this.entries.set(key, hit);
    return hit.value;
  }

  /** Whether `key` is stored; recency is unchanged. */
  has(key: K): boolean {
    return this.entries.has(key);
  }

  /** Store `value` as the most recent entry, then evict the least recent entries beyond the limits. */
  set(key: K, value: V): void {
    this.delete(key);
    const size = this.sizeOf(value);
    if (size > this.maxBytes) return;
    this.entries.set(key, { value, size });
    this.total += size;
    for (const [oldest, entry] of this.entries) {
      if (this.entries.size <= this.maxEntries && this.total <= this.maxBytes) break;
      if (oldest === key) break;
      this.entries.delete(oldest);
      this.total -= entry.size;
    }
  }

  /** Remove `key`; true when it was stored. */
  delete(key: K): boolean {
    const hit = this.entries.get(key);
    if (!hit) return false;
    this.entries.delete(key);
    this.total -= hit.size;
    return true;
  }

  /** Remove every entry. */
  clear(): void {
    this.entries.clear();
    this.total = 0;
  }

  /** Number of entries. */
  get size(): number {
    return this.entries.size;
  }

  /** Sum of `sizeOf` over the stored values. */
  get bytes(): number {
    return this.total;
  }

  /** Keys from least to most recently used. */
  keys(): K[] {
    return [...this.entries.keys()];
  }
}
