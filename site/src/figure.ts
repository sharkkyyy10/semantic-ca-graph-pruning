import { SERIES } from "./chart";
import { edgesBetween, mixedCut, type Tile, type TileSource } from "./cut";
import { type Demo, finestFitting, levelTokens } from "./data";

/** One drawable element: a node of some level, at an (interpolated) position. */
interface Item {
  level: number;
  idx: number;
  x: number;
  y: number;
  r: number;
  type: number;
  size: number;
  shown: boolean;
}

type Mode = "level" | "zoom" | "query";

const MIN_BUDGET = 32;
const PAD = 24;

export interface FigureOptions {
  demo: Demo;
  source: (version: number) => Promise<TileSource>;
  version: HTMLInputElement | null;
  canvas: HTMLCanvasElement;
  slider: HTMLInputElement;
  budgetOut: HTMLOutputElement;
  status: HTMLElement;
  yaml: HTMLTextAreaElement;
  query: HTMLInputElement;
  reset: HTMLButtonElement;
  motion: boolean;
}

export class Figure {
  private mode: Mode = "level";
  private items: Item[] = [];
  private edges: [number, number, number][] = [];
  private zoomed: { level: number; idx: number }[] = [];
  private highlight = new Set<string>();
  private anim = 0;
  private readonly maxBudget: number;
  private readonly index: Map<string, number>[];

  constructor(private readonly o: FigureOptions) {
    const lv0 = o.demo.levels[0];
    this.maxBudget = lv0 ? levelTokens(lv0) : 4096;
    this.index = o.demo.levels.map((lv) => new Map(lv.ids.map((cid, i) => [String(cid), i])));
    o.slider.addEventListener("input", () => {
      if (this.mode === "query") void this.runQuery();
      else this.showLevel();
    });
    o.canvas.addEventListener("click", (ev) => this.onClick(ev));
    o.version?.addEventListener("input", () => {
      if (this.mode === "query") void this.runQuery();
    });
    o.query.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        void this.runQuery();
      }
    });
    o.reset.addEventListener("click", () => {
      this.o.query.value = "";
      this.showLevel();
    });
    window.addEventListener("resize", () => this.draw());
  }

  budget(): number {
    const t = Number(this.o.slider.value) / 1000;
    const b = Math.exp(Math.log(MIN_BUDGET) + t * (Math.log(this.maxBudget) - Math.log(MIN_BUDGET)));
    return Math.round(b);
  }

  setBudget(b: number): void {
    const t = (Math.log(b) - Math.log(MIN_BUDGET)) / (Math.log(this.maxBudget) - Math.log(MIN_BUDGET));
    this.o.slider.value = String(Math.round(Math.min(1, Math.max(0, t)) * 1000));
  }

  /** Uniform view: the finest level that fits, morphing towards the next finer level as the budget grows. */
  showLevel(): void {
    this.mode = "level";
    this.zoomed = [];
    this.highlight.clear();
    const { levels } = this.o.demo;
    const b = this.budget();
    const li = finestFitting(levels, b);
    const lv = levels[li];
    if (!lv) return;
    const finer = li > 0 ? levels[li - 1] : undefined;
    let t = 0;
    if (finer) {
      const lo = Math.log(Math.max(1, levelTokens(lv)));
      const hi = Math.log(levelTokens(finer));
      t = Math.min(1, Math.max(0, (Math.log(b) - lo) / (hi - lo)));
    }
    t = t * t * (3 - 2 * t);
    if (finer && t > 0.02) {
      this.items = finer.ids.map((_, i) => {
        const p = finer.parent[i] ?? 0;
        return {
          level: li - 1,
          idx: i,
          x: lerp(lv.x[p] ?? 0, finer.x[i] ?? 0, t),
          y: lerp(lv.y[p] ?? 0, finer.y[i] ?? 0, t),
          r: lerp(lv.r[p] ?? 0, finer.r[i] ?? 0, t),
          type: finer.type[i] ?? 0,
          size: finer.size[i] ?? 1,
          shown: true,
        };
      });
      this.edges = finer.edges;
    } else {
      this.items = lv.ids.map((_, i) => item(this.o.demo, li, i, true));
      this.edges = lv.edges;
    }
    const lines = packLines(lv.lines, lv.size, b);
    this.render(lines, b, `level ${li} of ${levels.length - 1} · ${lv.k} nodes`, lv.k);
  }

  private onClick(ev: MouseEvent): void {
    const hit = this.hitTest(ev);
    if (!hit || hit.level === 0) return;
    if (this.mode !== "zoom") {
      const base = this.items[0]?.level ?? 0;
      this.zoomed = this.items
        .filter((it) => it.level === base)
        .map((it) => ({ level: it.level, idx: it.idx }));
      this.mode = "zoom";
    }
    this.zoomInto(hit.level, hit.idx);
  }

  /** Replace one super-node by its children, animating them out of the parent's position. */
  zoomInto(level: number, idx: number): void {
    const { levels } = this.o.demo;
    const below = levels[level - 1];
    if (!below) return;
    const kids = below.parent.flatMap((p, i) => (p === idx ? [i] : []));
    this.zoomed = this.zoomed.filter((z) => !(z.level === level && z.idx === idx));
    for (const k of kids) this.zoomed.push({ level: level - 1, idx: k });
    const parentItem = item(this.o.demo, level, idx, true);
    const target = this.zoomed.map((z) => item(this.o.demo, z.level, z.idx, true));
    const lines = this.zoomed.map((z) => levels[z.level]?.lines[z.idx] ?? "");
    const text = lines.map((l) => `${l}\n`).join("");
    this.edges = [];
    this.highlight = new Set(kids.map((k) => `${level - 1}:${k}`));
    this.animate(target, (t) =>
      target.map((it) =>
        this.highlight.has(`${it.level}:${it.idx}`)
          ? {
              ...it,
              x: lerp(parentItem.x, it.x, t),
              y: lerp(parentItem.y, it.y, t),
              r: lerp(parentItem.r, it.r, t),
            }
          : it,
      ),
    );
    this.renderText(
      text,
      `zoomed into ${kids.length} members · ${this.zoomed.length} nodes`,
      this.zoomed.length,
    );
  }

  /** Mixed-resolution cut for the entities named in the query box. */
  async runQuery(): Promise<void> {
    const q = this.findEntities(this.o.query.value);
    if (q.length === 0) {
      this.o.status.textContent = "no entity of the graph is named in the query";
      this.o.status.dataset.mode = "level";
      this.showLevel();
      return;
    }
    this.mode = "query";
    const b = this.budget();
    const version = Number(this.o.version?.value ?? 0);
    const ctx = (await mixedCut(await this.o.source(version), q, [b])).get(b);
    if (!ctx) return;
    const shown = new Set(ctx.shown.map((t) => `${t.l}:${t.c}`));
    this.items = ctx.frontier.map((t) => this.tileItem(t, shown.has(`${t.l}:${t.c}`)));
    const shownIdx = new Set(ctx.frontier.flatMap((t, i) => (shown.has(`${t.l}:${t.c}`) ? [i] : [])));
    this.edges = edgesBetween(ctx.frontier).filter(([a, b]) => shownIdx.has(a) && shownIdx.has(b));
    this.highlight = new Set(q.map((x) => `0:${x}`));
    this.render(
      ctx.text,
      b,
      `${this.versionLabel()}mixed cut · ${ctx.shown.length} lines of ${ctx.frontier.length} elements · ${ctx.fetched.length} tiles`,
      ctx.frontier.length,
    );
  }

  private tileItem(t: Tile, shown: boolean): Item {
    const idx = this.index[t.l]?.get(String(t.c));
    if (idx !== undefined) return item(this.o.demo, t.l, idx, shown);
    // an element of an older version that the newest layout does not have: draw it at its first entity
    const leaf = item(this.o.demo, 0, this.index[0]?.get(String(t.c)) ?? 0, shown);
    return { ...leaf, level: t.l, r: leaf.r * Math.sqrt(t.n), size: t.n };
  }

  private versionLabel(): string {
    const v = Number(this.o.version?.value ?? 0);
    const info = this.o.demo.versions?.find((x) => x.version === v);
    return info ? `version ${v} (${info.label}) · ` : "";
  }

  findEntities(text: string): number[] {
    const names = this.o.demo.names;
    const low = text.toLowerCase();
    const taken = new Array<boolean>(low.length).fill(false);
    const hits: [number, number][] = [];
    const order = names
      .map((n, i) => [n, i] as const)
      .sort((a, b) => b[0].length - a[0].length || a[1] - b[1]);
    for (const [name, i] of order) {
      const nm = name.toLowerCase();
      let at = low.indexOf(nm);
      while (at >= 0) {
        const end = at + nm.length;
        const okBefore = at === 0 || !/[a-z0-9]/i.test(low[at - 1] ?? "");
        const okAfter = end === low.length || !/[a-z0-9]/i.test(low[end] ?? "");
        if (okBefore && okAfter && !taken.slice(at, end).some(Boolean)) {
          for (let j = at; j < end; j++) taken[j] = true;
          hits.push([at, i]);
          break;
        }
        at = low.indexOf(nm, at + 1);
      }
    }
    return hits.sort((a, b) => a[0] - b[0]).map((h) => h[1]);
  }

  private render(text: string, budget: number, label: string, nodes: number): void {
    this.o.budgetOut.textContent = `${budget.toLocaleString("en")} tokens`;
    this.renderText(text, label, nodes);
    this.draw();
  }

  private renderText(text: string, label: string, nodes: number): void {
    const tokens = Math.ceil(text.length / 4);
    this.o.yaml.value = text;
    this.o.yaml.dataset.tokens = String(tokens);
    this.o.status.textContent = `${label} · ${tokens.toLocaleString("en")} tokens of YAML`;
    this.o.status.dataset.nodes = String(nodes);
    this.o.status.dataset.mode = this.mode;
    this.o.status.dataset.tokens = String(tokens);
  }

  private animate(target: Item[], frame: (t: number) => Item[]): void {
    cancelAnimationFrame(this.anim);
    if (!this.o.motion) {
      this.items = target;
      this.draw();
      return;
    }
    const start = performance.now();
    const step = (now: number) => {
      const t = Math.min(1, (now - start) / 450);
      this.items = frame(t * t * (3 - 2 * t));
      this.draw();
      if (t < 1) this.anim = requestAnimationFrame(step);
    };
    this.anim = requestAnimationFrame(step);
  }

  private hitTest(ev: MouseEvent): Item | undefined {
    const box = this.o.canvas.getBoundingClientRect();
    const px = ev.clientX - box.left;
    const py = ev.clientY - box.top;
    let best: Item | undefined;
    let bestD = Number.POSITIVE_INFINITY;
    for (const it of this.items) {
      const [sx, sy] = this.toScreen(it, box.width, box.height);
      const d = Math.hypot(sx - px, sy - py);
      if (d <= Math.max(10, it.r * this.scale(box.width, box.height) + 4) && d < bestD) {
        best = it;
        bestD = d;
      }
    }
    return best;
  }

  private scale(w: number, h: number): number {
    return Math.min(w, h) - 2 * PAD;
  }

  private toScreen(it: Item, w: number, h: number): [number, number] {
    const s = this.scale(w, h);
    return [(w - s) / 2 + it.x * s, (h - s) / 2 + it.y * s];
  }

  draw(): void {
    const c = this.o.canvas;
    const box = c.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(box.width));
    const h = Math.max(1, Math.round(box.height));
    if (c.width !== w * dpr || c.height !== h * dpr) {
      c.width = w * dpr;
      c.height = h * dpr;
    }
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const s = this.scale(w, h);
    const pos = this.items.map((it) => this.toScreen(it, w, h));
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(31, 35, 40, 0.12)";
    ctx.beginPath();
    for (const [a, b] of this.edges) {
      const pa = pos[a];
      const pb = pos[b];
      if (!pa || !pb) continue;
      ctx.moveTo(pa[0], pa[1]);
      ctx.lineTo(pb[0], pb[1]);
    }
    ctx.stroke();
    const targets: { x: number; y: number; level: number; idx: number; size: number }[] = [];
    this.items.forEach((it, i) => {
      const p = pos[i];
      if (!p) return;
      const r = Math.max(2, it.r * s);
      ctx.beginPath();
      ctx.arc(p[0], p[1], r, 0, Math.PI * 2);
      ctx.globalAlpha = it.shown ? 0.9 : 0.22;
      ctx.fillStyle = SERIES[it.type % SERIES.length] ?? "#1F6FB2";
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.lineWidth = r > 6 ? 2 : 1;
      ctx.strokeStyle = "#FFFFFF";
      ctx.stroke();
      if (this.highlight.has(`${it.level}:${it.idx}`)) {
        ctx.beginPath();
        ctx.arc(p[0], p[1], r + 4, 0, Math.PI * 2);
        ctx.strokeStyle = "#1F2328";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      if (it.level > 0 && it.size > 1)
        targets.push({ x: p[0], y: p[1], level: it.level, idx: it.idx, size: it.size });
    });
    targets.sort((a, b) => b.size - a.size);
    c.dataset.targets = JSON.stringify(
      targets.slice(0, 8).map((t) => ({ ...t, x: Math.round(t.x), y: Math.round(t.y) })),
    );
  }
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function item(demo: Demo, level: number, idx: number, shown: boolean): Item {
  const lv = demo.levels[level];
  return {
    level,
    idx,
    x: lv?.x[idx] ?? 0,
    y: lv?.y[idx] ?? 0,
    r: lv?.r[idx] ?? 0,
    type: lv?.type[idx] ?? 0,
    size: lv?.size[idx] ?? 1,
    shown,
  };
}

/** Uniform view text: the whole level when it fits, else its largest super-nodes first (as in Python). */
export function packLines(lines: string[], sizes: number[], budget: number): string {
  const total = lines.reduce((s, l) => s + l.length + 1, 0);
  if (total <= 4 * budget) return lines.map((l) => `${l}\n`).join("");
  const order = lines.map((l, i) => ({ l, i, s: sizes[i] ?? 0 })).sort((a, b) => b.s - a.s || a.i - b.i);
  let used = 0;
  const out: string[] = [];
  for (const o of order) {
    if (used + o.l.length + 1 <= 4 * budget) {
      out.push(`${o.l}\n`);
      used += o.l.length + 1;
    }
  }
  return out.join("");
}
