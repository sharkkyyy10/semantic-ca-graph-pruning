// Render public/og.png (1200x630) from the committed demo data and results. Run: node scripts/og.mjs
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..");
const font = (p) => readFileSync(join(root, "node_modules", p)).toString("base64");
const serif = font("@fontsource/newsreader/files/newsreader-latin-600-normal.woff2");
const mono = font("@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-400-normal.woff2");
const demo = JSON.parse(readFileSync(join(root, "public/data/hierarchy.json"), "utf8"));
const mbb = JSON.parse(readFileSync(join(root, "public/data/mbb.json"), "utf8"));
const colours = ["#1F6FB2", "#f47230", "#00b894", "#f2a600"];
const level = demo.levels[Math.min(5, demo.levels.length - 1)];
const circles = level.x
  .map((x, i) => {
    const cx = 700 + x * 460;
    const cy = 85 + level.y[i] * 460;
    const r = Math.max(3, level.r[i] * 460);
    return `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${colours[level.type[i] % 4]}" opacity="0.9" stroke="#FBFAF6" stroke-width="2"/>`;
  })
  .join("");
const at = (method, budget) =>
  mbb.runs.find((r) => r.method === method)?.points.find((p) => p.budget === budget)?.quality;
const ours = at("ours:mixed", 256);
const line =
  ours === undefined
    ? `${demo.world.entities} entities, ${demo.levels.length} levels, one static archive.`
    : `${ours.toFixed(2)} answer-support recall at 256 tokens; ${demo.levels.length} levels from one static archive.`;
const html = `<!doctype html><html><head><style>
@font-face{font-family:N;src:url(data:font/woff2;base64,${serif})}
@font-face{font-family:M;src:url(data:font/woff2;base64,${mono})}
body{margin:0;width:1200px;height:630px;background:#FBFAF6;color:#1F2328;font-family:N}
.k{font:20px M;color:#1F6FB2;letter-spacing:.05em;position:absolute;left:72px;top:72px}
h1{position:absolute;left:72px;top:110px;width:600px;font-size:72px;line-height:1.06;margin:0}
p{position:absolute;left:72px;top:430px;width:580px;font:22px/1.5 M;color:#4A4F55;margin:0}
svg{position:absolute;left:0;top:0}
</style></head><body>
<svg width="1200" height="630">${circles}<line x1="0" y1="600" x2="1200" y2="600" stroke="#E6E2D8"/></svg>
<div class="k">MEANING BUDGET LAB · SEMANTIC CA GRAPH PRUNING</div>
<h1>One graph, every level of detail.</h1>
<p>${line}</p>
</body></html>`;
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1200, height: 630 } });
await page.setContent(html);
await page.evaluate(() => document.fonts.ready);
await page.screenshot({ path: join(root, "public/og.png") });
await browser.close();
console.log("wrote public/og.png");
