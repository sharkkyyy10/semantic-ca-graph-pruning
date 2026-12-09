import "@fontsource/newsreader/400.css";
import "@fontsource/newsreader/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "./style.css";
import { bytesChart, LABELS, recallChart, recallTable, SERIES } from "./chart";
import type { TileSource } from "./cut";
import { type Demo, loadJson, type Mbb } from "./data";
import { Figure } from "./figure";
import { KgtArchive, type KgtView } from "./kgt/reader";

const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
document.documentElement.dataset.motion = reduced ? "off" : "on";

function $<T extends HTMLElement>(sel: string): T {
  const node = document.querySelector<T>(sel);
  if (!node) throw new Error(`missing ${sel}`);
  return node;
}

/** Tiles come from the static archive by range request; one archive (and block cache) for every version. */
function makeSource(demo: Demo): (version: number) => Promise<TileSource> {
  const archive = new KgtArchive(`/data/${demo.archive}`);
  return async (version: number): Promise<KgtView> => archive.view(version > 0 ? version : undefined);
}

/** Time travel is on unless the site is built with VITE_MOONSHOT=0. */
const MOONSHOT = import.meta.env.VITE_MOONSHOT !== "0";

function initVersions(demo: Demo): HTMLInputElement | null {
  const box = $<HTMLDivElement>("#version-controls");
  const versions = demo.versions ?? [];
  if (!MOONSHOT || versions.length < 2) {
    box.hidden = true;
    return null;
  }
  const input = $<HTMLInputElement>("#version");
  const out = $<HTMLOutputElement>("#version-out");
  input.max = String(versions.length);
  input.value = String(versions.length);
  const show = () => {
    const v = versions[Number(input.value) - 1];
    out.textContent = v ? `${v.version} of ${versions.length}: ${v.label}` : "latest";
  };
  input.addEventListener("input", show);
  show();
  return input;
}

async function initFigure(): Promise<void> {
  const status = $<HTMLParagraphElement>("[data-testid=figure-status]");
  try {
    const demo = await loadJson<Demo>("/data/hierarchy.json");
    const source = makeSource(demo);
    const fig = new Figure({
      demo,
      source,
      canvas: $<HTMLCanvasElement>("#graph"),
      slider: $<HTMLInputElement>("#budget"),
      budgetOut: $<HTMLOutputElement>("#budget-out"),
      status,
      yaml: $<HTMLTextAreaElement>("[data-testid=yaml]"),
      query: $<HTMLInputElement>("#query"),
      reset: $<HTMLButtonElement>("#reset"),
      motion: !reduced,
      version: initVersions(demo),
    });
    const names = $<HTMLDataListElement>("#entity-names");
    for (const n of demo.names) {
      const opt = document.createElement("option");
      opt.value = n;
      names.append(opt);
    }
    const examples = $<HTMLSelectElement>("#examples");
    demo.questions.forEach((q, i) => {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = q.text;
      examples.append(opt);
    });
    examples.addEventListener("change", () => {
      const q = demo.questions[Number(examples.value)];
      if (!q) return;
      $<HTMLInputElement>("#query").value = q.text;
      void fig.runQuery();
    });
    const legend = $<HTMLUListElement>("#type-legend");
    demo.types.forEach((t, i) => {
      const li = document.createElement("li");
      const sw = document.createElement("span");
      sw.className = "swatch";
      sw.style.background = SERIES[i % SERIES.length] ?? "#1F6FB2";
      li.append(sw, t);
      legend.append(li);
    });
    fig.setBudget(400);
    fig.showLevel();
  } catch (e) {
    status.textContent = `could not load the demo graph (${(e as Error).message})`;
  }
}

async function initResults(): Promise<void> {
  const summary = $<HTMLParagraphElement>("#results-summary");
  try {
    const mbb = await loadJson<Mbb>("/data/mbb.json");
    recallChart($<HTMLDivElement>("#recall-chart"), mbb);
    recallTable($<HTMLDivElement>("#recall-table"), mbb);
    bytesChart($<HTMLDivElement>("#bytes-host"), mbb);
    const at = (method: string, budget: number) =>
      mbb.runs.find((r) => r.method === method)?.points.find((p) => p.budget === budget)?.quality;
    const fmt = (v: number | undefined) => (v === undefined ? "n/a" : v.toFixed(3));
    const n = mbb.runs[0]?.points[0]?.n ?? 0;
    const w = mbb.world;
    summary.textContent =
      `${n} multi-hop questions on a seeded world of ${w?.entities ?? "?"} entities and ${w?.facts ?? "?"} facts. ` +
      `${LABELS["ours:mixed"]}: ${fmt(at("ours:mixed", 64))} support recall at 64 tokens and ` +
      `${fmt(at("ours:mixed", 256))} at 256; ${LABELS["baseline:flat_ppr"]}: ${fmt(at("baseline:flat_ppr", 64))} ` +
      `and ${fmt(at("baseline:flat_ppr", 256))}; ${LABELS["baseline:leiden_summaries"]}: ` +
      `${fmt(at("baseline:leiden_summaries", 64))} and ${fmt(at("baseline:leiden_summaries", 256))}.`;
  } catch (e) {
    summary.textContent = `could not load the results (${(e as Error).message})`;
  }
}

void initFigure();
void initResults();
