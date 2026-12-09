/**
 * The query-focused mixed-resolution cut, computed from tiles only (a port of `scagp.budget.Cutter.mixed`).
 *
 * The frontier starts at the top level; the path to every query entity is expanded; then the super-node with
 * the most personalised PageRank mass on the frontier graph is expanded, one budget-independent step at a
 * time. Lines are packed by mass per character. Every tile it reads goes through the `TileSource`, so the
 * source's request log is exactly the set of tiles this cut needs.
 */

/** `[offset, length, sha256 prefix hex]` of a block in the archive. */
export type BlockRef = [number, number, string];
/** `[neighbour cluster id, fact count, neighbour's ancestor ids at levels l+1.. up to the shared ancestor]`. */
export type TileEdge = [number, number, number[]];

/** The record of one canonical element (see `scagp.tiles`). */
export interface Tile {
  l: number;
  c: number;
  n: number;
  u: number;
  line: string;
  e: TileEdge[];
  /** the element's bundle (its children's records); super-nodes only */
  b?: BlockRef;
}

export interface TileMeta {
  levels: number[];
  top: Tile[];
}

export interface TileSource {
  meta(): Promise<TileMeta>;
  /** The records of an element's children (one range request, verified against `t.b`). */
  bundle(t: Tile): Promise<Tile[]>;
  /** Ancestor cluster ids of an entity at levels 1..top. */
  locate(entity: number): Promise<number[]>;
}

export interface CutContext {
  budget: number;
  text: string;
  tokens: number;
  shown: Tile[];
  fetched: string[];
  frontier: Tile[];
  mass: Map<string, number>;
}

export const TOKENS_PER_EXPANSION = 4;
export const PPR_RESTART = 0.25;
export const PPR_ITERATIONS = 30;

export const tileKey = (level: number, cluster: number): string => `${level}:${cluster}`;

function round12(x: number): number {
  return Math.round(x * 1e12) / 1e12;
}

function cmpElement(a: Tile, b: Tile): number {
  return a.l - b.l || a.c - b.c;
}

class Frontier {
  readonly elems: Tile[] = [];
  private readonly index = new Map<string, number>();
  readonly fetched: string[] = [];

  register(i: number, t: Tile): void {
    for (let lvl = t.l; lvl <= t.u; lvl++) this.index.set(tileKey(lvl, t.c), i);
  }

  unregister(t: Tile): void {
    for (let lvl = t.l; lvl <= t.u; lvl++) this.index.delete(tileKey(lvl, t.c));
  }

  find(level: number, cluster: number): number | undefined {
    return this.index.get(tileKey(level, cluster));
  }

  /** Frontier index of the element holding entity `leaf` (needs the leaf's ancestor chain). */
  owner(leaf: number, chain: number[]): number {
    const direct = this.find(0, leaf);
    if (direct !== undefined) return direct;
    for (let j = 0; j < chain.length; j++) {
      const hit = this.find(j + 1, chain[j] ?? -1);
      if (hit !== undefined) return hit;
    }
    throw new Error(`entity ${leaf} is not covered by the frontier`);
  }
}

async function expand(src: TileSource, f: Frontier, idx: number): Promise<void> {
  const e = f.elems[idx];
  if (!e) throw new Error("bad frontier index");
  f.fetched.push(tileKey(e.l, e.c));
  const kids = await src.bundle(e);
  f.unregister(e);
  kids.forEach((kid, j) => {
    const at = j === 0 ? idx : f.elems.length;
    f.elems[at] = kid;
    f.register(at, kid);
  });
}

/** Weighted edges `[i, j, facts]` (i < j) between any set of disjoint elements, read from their tiles. */
export function edgesBetween(tiles: Tile[]): [number, number, number][] {
  const f = new Frontier();
  tiles.forEach((t, i) => {
    f.elems[i] = t;
    f.register(i, t);
  });
  const out: [number, number, number][] = [];
  frontierGraph(f).forEach((row, i) => {
    for (const [j, w] of row) if (i < j) out.push([i, j, w]);
  });
  return out;
}

/** Symmetric weighted adjacency of the frontier graph, read from the finer element of every pair. */
function frontierGraph(f: Frontier): Map<number, number>[] {
  const adj: Map<number, number>[] = f.elems.map(() => new Map());
  f.elems.forEach((a, ia) => {
    for (const [x, w, chain] of a.e) {
      let ib = f.find(a.l, x);
      for (let j = 0; ib === undefined && j < chain.length; j++) ib = f.find(a.l + 1 + j, chain[j] ?? -1);
      if (ib === undefined || ib === ia) continue;
      const b = f.elems[ib];
      if (!b) continue;
      if (a.l < b.l || (a.l === b.l && a.c < b.c)) {
        adj[ia]?.set(ib, (adj[ia]?.get(ib) ?? 0) + w);
        adj[ib]?.set(ia, (adj[ib]?.get(ia) ?? 0) + w);
      }
    }
  });
  return adj;
}

export function personalisedPageRank(adj: Map<number, number>[], seed: Float64Array): Float64Array {
  const m = adj.length;
  const deg = new Float64Array(m);
  adj.forEach((row, i) => {
    let s = 0;
    for (const w of row.values()) s += w;
    deg[i] = s;
  });
  let p = Float64Array.from(seed);
  for (let it = 0; it < PPR_ITERATIONS; it++) {
    const spread = new Float64Array(m);
    let dangling = 0;
    for (let i = 0; i < m; i++) {
      const pi = p[i] ?? 0;
      const d = deg[i] ?? 0;
      if (d === 0) {
        dangling += pi;
        continue;
      }
      for (const [j, w] of adj[i] ?? []) spread[j] = (spread[j] ?? 0) + (pi * w) / d;
    }
    const next = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      const s = seed[i] ?? 0;
      next[i] = PPR_RESTART * s + (1 - PPR_RESTART) * ((spread[i] ?? 0) + dangling * s);
    }
    p = next;
  }
  return p;
}

function charsOf(t: Tile): number {
  return t.line.length + 1;
}

function pack(ordered: Tile[], budget: number): Tile[] {
  const limit = 4 * budget;
  let used = 0;
  const chosen: Tile[] = [];
  for (const t of ordered) {
    const c = charsOf(t);
    if (used + c <= limit) {
      chosen.push(t);
      used += c;
    }
  }
  return chosen;
}

function select(f: Frontier, mass: Float64Array, budget: number, first: Tile[]): CutContext {
  const order = f.elems
    .map((t, i) => ({ t, i, d: Math.round(((mass[i] ?? 0) / charsOf(t)) * 1e14) / 1e14 }))
    .sort((a, b) => b.d - a.d || cmpElement(a.t, b.t));
  const firsts = [...new Set(first)];
  const firstSet = new Set(firsts);
  const rest = order.map((o) => o.t).filter((t) => !firstSet.has(t));
  const shown = pack([...firsts, ...rest], budget);
  const text = shown.map((t) => `${t.line}\n`).join("");
  const massMap = new Map<string, number>();
  f.elems.forEach((t, i) => {
    massMap.set(tileKey(t.l, t.c), mass[i] ?? 0);
  });
  return {
    budget,
    text,
    tokens: Math.ceil(text.length / 4),
    shown,
    fetched: [...new Set(f.fetched)],
    frontier: [...f.elems],
    mass: massMap,
  };
}

/** One progressive descent; a context per budget (budgets in tokens). */
export async function mixedCut(
  src: TileSource,
  query: number[],
  budgets: number[],
): Promise<Map<number, CutContext>> {
  const meta = await src.meta();
  const f = new Frontier();
  meta.top.forEach((t, i) => {
    f.elems[i] = t;
    f.register(i, t);
  });
  const chains = new Map<number, number[]>();
  for (const q of query) chains.set(q, await src.locate(q));
  const ownerOf = (q: number): number => f.owner(q, chains.get(q) ?? []);
  for (const q of query) {
    for (;;) {
      const idx = ownerOf(q);
      if (f.elems[idx]?.l === 0) break;
      await expand(src, f, idx);
    }
  }
  const pending = [...new Set(budgets)].sort((a, b) => a - b);
  const out = new Map<number, CutContext>();
  let step = 0;
  while (pending.length > 0) {
    const m = f.elems.length;
    const seed = new Float64Array(m);
    if (query.length > 0) {
      for (const q of query) seed[ownerOf(q)] = (seed[ownerOf(q)] ?? 0) + 1;
    } else {
      f.elems.forEach((t, i) => {
        seed[i] = t.n;
      });
    }
    let total = 0;
    for (const s of seed) total += s;
    for (let i = 0; i < m; i++) seed[i] = (seed[i] ?? 0) / total;
    const mass = personalisedPageRank(frontierGraph(f), seed);
    const expandable: number[] = [];
    f.elems.forEach((t, i) => {
      if (t.l > 0) expandable.push(i);
    });
    while (pending.length > 0) {
      const b = pending[0] ?? 0;
      if (Math.floor(b / TOKENS_PER_EXPANSION) > step && expandable.length > 0) break;
      pending.shift();
      const first = query.map((q) => f.elems[ownerOf(q)]).filter((t): t is Tile => t !== undefined);
      out.set(b, select(f, mass, b, first));
    }
    if (pending.length === 0 || expandable.length === 0) continue;
    let best = expandable[0] ?? 0;
    for (const i of expandable) {
      const a = round12(mass[i] ?? 0);
      const bm = round12(mass[best] ?? 0);
      const ti = f.elems[i];
      const tb = f.elems[best];
      if (!ti || !tb) continue;
      if (a > bm || (a === bm && cmpElement(ti, tb) < 0)) best = i;
    }
    await expand(src, f, best);
    step++;
  }
  return out;
}
