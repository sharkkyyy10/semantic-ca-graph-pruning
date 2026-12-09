import { describe, expect, it } from "vitest";
import worker from "../../worker/index.js";

const bytes = Uint8Array.from({ length: 100 }, (_, i) => i);
const env = {
  ASSETS: {
    fetch: async (req: Request) => {
      const path = new URL(req.url).pathname;
      if (path === "/data/a.kgt")
        return new Response(bytes, { headers: { "content-type": "application/octet-stream" } });
      if (path === "/index.html") return new Response("<title>Semantic CA Graph Pruning</title>");
      return new Response("missing", { status: 404 });
    },
  },
};

async function get(path: string, headers: Record<string, string> = {}): Promise<Response> {
  return worker.fetch(new Request(`https://x.test${path}`, { headers }), env);
}

describe("edge worker", () => {
  it("answers the health check", async () => {
    expect(await (await get("/healthz")).text()).toBe("ok");
  });

  it("serves byte ranges with 206 and Content-Range", async () => {
    const r = await get("/data/a.kgt", { range: "bytes=10-19" });
    expect(r.status).toBe(206);
    expect(r.headers.get("content-range")).toBe("bytes 10-19/100");
    expect([...new Uint8Array(await r.arrayBuffer())]).toEqual([10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
    const tail = await get("/data/a.kgt", { range: "bytes=-4" });
    expect(tail.headers.get("content-range")).toBe("bytes 96-99/100");
    const open = await get("/data/a.kgt", { range: "bytes=98-" });
    expect((await open.arrayBuffer()).byteLength).toBe(2);
    const clipped = await get("/data/a.kgt", { range: "bytes=95-500" });
    expect(clipped.headers.get("content-range")).toBe("bytes 95-99/100");
  });

  it("rejects unsatisfiable ranges and passes through requests without one", async () => {
    const bad = await get("/data/a.kgt", { range: "bytes=200-300" });
    expect(bad.status).toBe(416);
    expect(bad.headers.get("content-range")).toBe("bytes */100");
    const whole = await get("/data/a.kgt");
    expect(whole.status).toBe(200);
    expect((await whole.arrayBuffer()).byteLength).toBe(100);
    const odd = await get("/data/a.kgt", { range: "items=0-3" });
    expect(odd.status).toBe(200);
  });

  it("falls back to index.html for unknown HTML routes", async () => {
    const r = await get("/some/route", { accept: "text/html" });
    expect(await r.text()).toContain("<title>Semantic CA Graph Pruning");
  });
});
