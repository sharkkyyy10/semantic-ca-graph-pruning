import type { Mbb } from "./data";

/** Fixed categorical order (validated: lightness band, chroma, CVD and normal-vision separation pass). */
export const SERIES = ["#1F6FB2", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"];

export const LABELS: Record<string, string> = {
  "ours:mixed": "Ours, mixed cut",
  "ours:mixed_identity": "Ours + identity, mixed cut",
  "ours:uniform": "Ours, one level",
  "baseline:leiden_summaries": "Leiden hierarchy",
  "baseline:random_similarity": "Random similarity",
  "baseline:random_cut": "Random cut",
  "baseline:flat_ppr": "Flat PPR (whole graph)",
};

const NS = "http://www.w3.org/2000/svg";

function el<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number>,
  parent?: Element,
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  parent?.appendChild(node);
  return node;
}

export interface LineSeries {
  name: string;
  color: string;
  points: { x: number; y: number; lo?: number; hi?: number }[];
}

export interface LineChartSpec {
  title: string;
  xLabel: string;
  yLabel: string;
  xTicks: number[];
  yMax: number;
  yFormat: (v: number) => string;
  series: LineSeries[];
  note: string;
}

/** A log2-x line chart with CI bands, a legend, a crosshair tooltip and a source note. */
export function lineChart(host: HTMLElement, spec: LineChartSpec): void {
  host.replaceChildren();
  const W = 720;
  const H = 360;
  const m = { l: 56, r: 16, t: 16, b: 48 };
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": spec.title, class: "chart" });
  const xs = spec.xTicks;
  const lx0 = Math.log2(xs[0] ?? 1);
  const lx1 = Math.log2(xs[xs.length - 1] ?? 2);
  const x = (v: number) => m.l + ((Math.log2(v) - lx0) / (lx1 - lx0)) * (W - m.l - m.r);
  const y = (v: number) => H - m.b - (v / spec.yMax) * (H - m.t - m.b);
  for (let i = 0; i <= 4; i++) {
    const v = (spec.yMax * i) / 4;
    el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), class: "grid" }, svg);
    el("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end", class: "tick" }, svg).textContent =
      spec.yFormat(v);
  }
  for (const t of xs) {
    el("text", { x: x(t), y: H - m.b + 18, "text-anchor": "middle", class: "tick" }, svg).textContent =
      t.toLocaleString("en");
  }
  el("text", { x: (m.l + W - m.r) / 2, y: H - 8, "text-anchor": "middle", class: "axis" }, svg).textContent =
    spec.xLabel;
  const yl = el("text", { x: 14, y: (m.t + H - m.b) / 2, "text-anchor": "middle", class: "axis" }, svg);
  yl.setAttribute("transform", `rotate(-90 14 ${(m.t + H - m.b) / 2})`);
  yl.textContent = spec.yLabel;
  for (const s of spec.series) {
    const band = s.points.filter((p) => p.lo !== undefined && p.hi !== undefined);
    if (band.length > 1) {
      const top = band.map((p) => `${x(p.x)},${y(p.hi ?? p.y)}`);
      const bottom = band.map((p) => `${x(p.x)},${y(p.lo ?? p.y)}`).reverse();
      el("polygon", { points: [...top, ...bottom].join(" "), fill: s.color, opacity: 0.12 }, svg);
    }
  }
  for (const s of spec.series) {
    el(
      "polyline",
      {
        points: s.points.map((p) => `${x(p.x)},${y(p.y)}`).join(" "),
        fill: "none",
        stroke: s.color,
        "stroke-width": 2,
      },
      svg,
    );
    for (const p of s.points) {
      el(
        "circle",
        { cx: x(p.x), cy: y(p.y), r: 4, fill: s.color, stroke: "#FBFAF6", "stroke-width": 2 },
        svg,
      );
    }
  }
  const cross = el("line", { y1: m.t, y2: H - m.b, class: "cross", visibility: "hidden" }, svg);
  const wrap = document.createElement("div");
  wrap.className = "chart-wrap";
  const tip = document.createElement("div");
  tip.className = "tooltip";
  tip.hidden = true;
  svg.addEventListener("pointermove", (ev) => {
    const box = svg.getBoundingClientRect();
    const px = ((ev.clientX - box.left) / box.width) * W;
    let best = xs[0] ?? 0;
    for (const t of xs) if (Math.abs(x(t) - px) < Math.abs(x(best) - px)) best = t;
    cross.setAttribute("x1", String(x(best)));
    cross.setAttribute("x2", String(x(best)));
    cross.setAttribute("visibility", "visible");
    tip.hidden = false;
    tip.replaceChildren();
    const head = document.createElement("strong");
    head.textContent = `${best.toLocaleString("en")} ${spec.xLabel.split(" (")[0]?.toLowerCase() ?? ""}`;
    tip.append(head);
    for (const s of spec.series) {
      const p = s.points.find((q) => q.x === best);
      if (!p) continue;
      const row = document.createElement("div");
      const sw = document.createElement("span");
      sw.className = "swatch";
      sw.style.background = s.color;
      row.append(sw, `${s.name}: ${spec.yFormat(p.y)}`);
      tip.append(row);
    }
    tip.style.left = `${Math.min(70, (x(best) / W) * 100)}%`;
  });
  svg.addEventListener("pointerleave", () => {
    cross.setAttribute("visibility", "hidden");
    tip.hidden = true;
  });
  const legend = document.createElement("ul");
  legend.className = "legend";
  for (const s of spec.series) {
    const li = document.createElement("li");
    const sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.background = s.color;
    li.append(sw, s.name);
    legend.append(li);
  }
  const note = document.createElement("p");
  note.className = "note";
  note.textContent = spec.note;
  wrap.append(svg, tip);
  host.append(legend, wrap, note);
}

export function recallChart(host: HTMLElement, mbb: Mbb): void {
  const budgets = mbb.runs[0]?.points.map((p) => p.budget) ?? [];
  lineChart(host, {
    title: "Answer-support recall against the token budget",
    xLabel: "Token budget (tokens, log scale)",
    yLabel: "Answer-support recall",
    xTicks: budgets,
    yMax: 1,
    yFormat: (v) => v.toFixed(2),
    series: mbb.runs.map((r, i) => ({
      name: LABELS[r.method] ?? r.method,
      color: SERIES[i % SERIES.length] ?? "#1F6FB2",
      points: r.points.map((p) => ({ x: p.budget, y: p.quality, lo: p.ci_low, hi: p.ci_high })),
    })),
    note: `Source: results/mbb.json (${mbb.generated_by}). Bands are bootstrap 95% intervals over ${
      mbb.runs[0]?.points[0]?.n ?? 0
    } questions.`,
  });
}

export function recallTable(host: HTMLElement, mbb: Mbb): void {
  const budgets = mbb.runs[0]?.points.map((p) => p.budget) ?? [];
  const table = document.createElement("table");
  const caption = document.createElement("caption");
  caption.textContent = "Answer-support recall (95% interval) by token budget";
  const head = document.createElement("tr");
  for (const h of ["Method", ...budgets.map((b) => b.toLocaleString("en"))]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = h;
    head.append(th);
  }
  const thead = document.createElement("thead");
  thead.append(head);
  const tbody = document.createElement("tbody");
  for (const r of mbb.runs) {
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = LABELS[r.method] ?? r.method;
    tr.append(th);
    for (const p of r.points) {
      const td = document.createElement("td");
      td.textContent = p.quality.toFixed(3);
      td.title = `${p.ci_low.toFixed(3)} to ${p.ci_high.toFixed(3)}`;
      tr.append(td);
    }
    tbody.append(tr);
  }
  table.append(caption, thead, tbody);
  host.replaceChildren(table);
}

export function bytesChart(host: HTMLElement, mbb: Mbb): void {
  const runs = mbb.bytes_transferred ?? [];
  if (runs.length === 0) return;
  const budgets = runs[0]?.points.map((p) => p.budget) ?? [];
  const max = Math.max(...runs.flatMap((r) => r.points.map((p) => p.bytes)));
  const order = mbb.runs.map((r) => r.method);
  lineChart(host, {
    title: "Bytes a client downloads against the token budget",
    xLabel: "Token budget (tokens, log scale)",
    yLabel: "Downloaded per question (kB)",
    xTicks: budgets,
    yMax: Math.ceil(max / 40000) * 40,
    yFormat: (v) => v.toFixed(0),
    series: runs
      .filter((r) => r.method !== "ours:uniform" && r.method !== "baseline:random_cut")
      .map((r) => ({
        name: LABELS[r.method] ?? r.method,
        color: SERIES[Math.max(0, order.indexOf(r.method)) % SERIES.length] ?? "#1F6FB2",
        points: r.points.map((p) => ({ x: p.budget, y: p.bytes / 1000 })),
      })),
    note:
      "Source: results/mbb.json (bytes_transferred). Hierarchies are read from their .kgt archive by range " +
      "request (header, trailer, meta, one locator page, one bundle per expansion); flat PPR downloads the " +
      "whole graph as gzipped JSON.",
  });
}
