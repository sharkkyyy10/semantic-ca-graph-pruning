import { readFileSync } from "node:fs";

/** A fetch stand-in that serves byte ranges of a local file, like a static host, and logs each request. */
export function fileFetcher(path: string, mutate?: (b: Uint8Array) => Uint8Array) {
  let bytes: Uint8Array = new Uint8Array(readFileSync(path));
  if (mutate) bytes = mutate(bytes);
  const log: string[] = [];
  const fetcher = async (_url: string, init: RequestInit): Promise<Response> => {
    const range = new Headers(init.headers).get("range") ?? "";
    log.push(range);
    const m = /^bytes=(\d+)-(\d+)$/.exec(range);
    if (!m) return new Response(bytes as BodyInit, { status: 200 });
    const start = Number(m[1]);
    const end = Math.min(Number(m[2]), bytes.length - 1);
    return new Response(bytes.slice(start, end + 1) as BodyInit, {
      status: 206,
      headers: { "content-range": `bytes ${start}-${end}/${bytes.length}` },
    });
  };
  return { fetcher, log, bytes };
}
