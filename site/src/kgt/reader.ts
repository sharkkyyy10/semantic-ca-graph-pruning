/**
 * Range-request reader for `.kgt` knowledge-graph tile archives (format version 1, see docs/KGT_FORMAT.md).
 *
 * Opening costs three requests: the 32-byte header (its Content-Range reveals the file size), the 64-byte
 * trailer of the requested version and its meta block (checked against the trailer's SHA-256 prefix). After
 * that, expanding a super-node is one range request for its bundle, checked against the hash in the record
 * that pointed to it (the bundles form a Merkle tree), and blocks are kept in an LRU cache.
 */
import type { BlockRef, Tile, TileMeta, TileSource } from "../cut";
import { LruCache } from "./lru";

export const HEADER_SIZE = 32;
export const TRAILER_SIZE = 64;

export interface RangeRequest {
  start: number;
  end: number;
  what: string;
}

export interface Trailer {
  version: number;
  dirOffset: number;
  dirLength: number;
  count: number;
  metaOffset: number;
  metaLength: number;
  prev: number;
  digest: Uint8Array;
}

export interface KgtMeta extends TileMeta {
  version: number;
  label: string;
  versions: { version: number; label: string; trailer: number | null }[];
  loc: BlockRef[];
  page: number;
  entities: number;
}

export class KgtError extends Error {}

type Fetcher = (url: string, init: RequestInit) => Promise<Response>;

const ascii = (b: Uint8Array) => String.fromCharCode(...b);
const hex = (b: Uint8Array) => [...b].map((x) => x.toString(16).padStart(2, "0")).join("");

async function gunzip(data: Uint8Array): Promise<Uint8Array> {
  const stream = new Blob([data as BlobPart]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function sha16(data: Uint8Array): Promise<string> {
  const d = await crypto.subtle.digest("SHA-256", data as BufferSource);
  return hex(new Uint8Array(d).slice(0, 16));
}

export function parseTrailer(raw: Uint8Array): Trailer {
  if (raw.length !== TRAILER_SIZE || ascii(raw.slice(0, 4)) !== "KGTV") throw new KgtError("bad trailer");
  const v = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  return {
    version: v.getUint32(4, true),
    dirOffset: Number(v.getBigUint64(8, true)),
    dirLength: v.getUint32(16, true),
    count: v.getUint32(20, true),
    metaOffset: Number(v.getBigUint64(24, true)),
    metaLength: v.getUint32(32, true),
    prev: Number(v.getBigUint64(36, true)),
    digest: raw.slice(44, 60),
  };
}

/** Shared state of one archive URL: its size, its versions and one block cache for all of them. */
export class KgtArchive {
  readonly log: RangeRequest[] = [];
  readonly cache = new LruCache<number, Uint8Array>(4096, 16 * 1024 * 1024, (b) => b.byteLength);
  private size = -1;
  private readonly views = new Map<number, Promise<KgtView>>();
  private latest: Promise<KgtView> | undefined;

  constructor(
    readonly url: string,
    private readonly fetcher: Fetcher = (u, i) => fetch(u, i),
  ) {}

  /** Fetch bytes `[start, end)`. */
  async range(start: number, end: number, what: string): Promise<Uint8Array> {
    this.log.push({ start, end, what });
    const res = await this.fetcher(this.url, { headers: { Range: `bytes=${start}-${end - 1}` } });
    if (res.status === 200) {
      // a server that ignores Range sends the whole file: take the slice (correct, just wasteful)
      const all = new Uint8Array(await res.arrayBuffer());
      if (this.size < 0) this.size = all.length;
      return all.slice(start, end);
    }
    if (res.status !== 206) throw new KgtError(`${this.url}: HTTP ${res.status}`);
    const total = /\/(\d+)$/.exec(res.headers.get("content-range") ?? "")?.[1];
    if (total && this.size < 0) this.size = Number(total);
    const body = new Uint8Array(await res.arrayBuffer());
    if (body.length !== end - start) throw new KgtError(`short read for ${what}`);
    return body;
  }

  private async header(): Promise<void> {
    if (this.size >= 0) return;
    const head = await this.range(0, HEADER_SIZE, "header");
    if (ascii(head.slice(0, 4)) !== "KGT1") throw new KgtError("not a KGT1 archive");
    const fmt = new DataView(head.buffer, head.byteOffset).getUint16(4, true);
    if (fmt !== 1) throw new KgtError(`unsupported format version ${fmt}`);
    if (this.size < 0) throw new KgtError("the server did not report the file size");
  }

  /** The newest version, or version `asOf` (as listed in the newest meta). */
  async view(asOf?: number): Promise<KgtView> {
    if (asOf === undefined) {
      this.latest ??= (async () => {
        await this.header();
        return this.load(this.size - TRAILER_SIZE);
      })();
      return this.latest;
    }
    const latest = await this.view();
    if (asOf === latest.info.version) return latest;
    let p = this.views.get(asOf);
    if (!p) {
      const v = latest.info.versions.find((x) => x.version === asOf);
      if (!v || v.trailer === null) throw new KgtError(`no version ${asOf}`);
      p = this.load(v.trailer);
      this.views.set(asOf, p);
    }
    return p;
  }

  private async load(trailerOffset: number): Promise<KgtView> {
    const t = parseTrailer(await this.range(trailerOffset, trailerOffset + TRAILER_SIZE, "trailer"));
    const blob = await this.range(t.metaOffset, t.metaOffset + t.metaLength, "meta");
    if ((await sha16(blob)) !== hex(t.digest)) throw new KgtError("meta failed its hash");
    return new KgtView(this, JSON.parse(new TextDecoder().decode(await gunzip(blob))) as KgtMeta);
  }

  /** Read and verify a block; `what` names it in the request log. */
  async block<T>(ref: BlockRef, what: string): Promise<T> {
    const [offset, length, digest] = ref;
    let blob = this.cache.get(offset);
    if (!blob) {
      blob = await this.range(offset, offset + length, what);
      if ((await sha16(blob)) !== digest) throw new KgtError(`${what} failed its hash`);
      this.cache.set(offset, blob);
    }
    return JSON.parse(new TextDecoder().decode(await gunzip(blob))) as T;
  }
}

/** One version of an archive, as a `TileSource` for the mixed cut. */
export class KgtView implements TileSource {
  constructor(
    private readonly archive: KgtArchive,
    readonly info: KgtMeta,
  ) {}

  async meta(): Promise<KgtMeta> {
    return this.info;
  }

  async bundle(t: Tile): Promise<Tile[]> {
    if (!t.b) throw new KgtError(`${t.l}:${t.c} has no children`);
    const doc = await this.archive.block<{ kids: Tile[] }>(t.b, `${t.l}:${t.c}`);
    return doc.kids;
  }

  async locate(entity: number): Promise<number[]> {
    const p = Math.floor(entity / this.info.page);
    const ref = this.info.loc[p];
    if (!ref) throw new KgtError(`no locator page for entity ${entity}`);
    const doc = await this.archive.block<{ chains: number[][] }>(ref, `loc:${p}`);
    const chain = doc.chains[entity % this.info.page];
    if (!chain) throw new KgtError(`entity ${entity} is not in the archive`);
    return chain;
  }
}
