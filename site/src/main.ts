import "@fontsource/newsreader/400.css";
import "@fontsource/newsreader/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "./style.css";

const BUDGETS = [64, 128, 256, 512, 1024, 2048];
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
document.documentElement.dataset.motion = reduced ? "off" : "on";

const slider = document.querySelector<HTMLInputElement>("#budget");
const out = document.querySelector<HTMLOutputElement>("#budget-out");
const status = document.querySelector<HTMLParagraphElement>("[data-testid=figure-status]");
const canvas = document.querySelector<HTMLCanvasElement>("#graph");

function draw(budget: number): void {
  if (!canvas || !status) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const nodes = Math.max(1, Math.round(budget / 16));
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (let i = 0; i < nodes; i++) {
    const a = (i / nodes) * Math.PI * 2;
    ctx.beginPath();
    ctx.arc(480 + Math.cos(a) * 200, 270 + Math.sin(a) * 200, 6, 0, Math.PI * 2);
    ctx.fillStyle = "#1F6FB2";
    ctx.fill();
  }
  status.dataset.nodes = String(nodes);
  status.textContent = `${nodes} nodes at ${budget} tokens`;
}

function update(): void {
  const budget = BUDGETS[Number(slider?.value ?? 3)] ?? 512;
  if (out) out.textContent = String(budget);
  draw(budget);
}

slider?.addEventListener("input", update);
update();
