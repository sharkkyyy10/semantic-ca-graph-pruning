import AxeBuilder from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";

async function ready(page: Page): Promise<void> {
  await page.goto("/");
  await expect(page.getByTestId("figure-status")).toHaveAttribute("data-mode", "level");
}

async function setSlider(page: Page, value: number): Promise<void> {
  await page.getByTestId("budget").fill(String(value));
}

test("home page loads with no console errors and no failed requests", async ({ page }) => {
  const errors: string[] = [];
  const failed: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("requestfailed", (r) => failed.push(r.url()));
  page.on("response", (r) => {
    if (r.status() >= 400) failed.push(`${r.status()} ${r.url()}`);
  });
  await ready(page);
  await expect(page.locator("#recall-chart svg")).toBeVisible();
  await page.waitForLoadState("networkidle");
  expect(errors).toEqual([]);
  expect(failed).toEqual([]);
});

test("title starts with the project name", async ({ page }) => {
  await page.goto("/");
  expect(await page.title()).toMatch(/^Semantic CA Graph Pruning/);
});

test("the budget slider changes the node count and the YAML fits the budget", async ({ page }) => {
  await ready(page);
  const status = page.getByTestId("figure-status");
  await setSlider(page, 0);
  const small = Number(await status.getAttribute("data-nodes"));
  await setSlider(page, 1000);
  await expect(status).not.toHaveAttribute("data-nodes", String(small));
  const large = Number(await status.getAttribute("data-nodes"));
  expect(large).toBeGreaterThan(small);
  for (const v of [0, 250, 500, 750]) {
    await setSlider(page, v);
    const budget = Number((await page.getByTestId("budget-out").textContent())?.replace(/[^0-9]/g, ""));
    const tokens = Number(await status.getAttribute("data-tokens"));
    expect(tokens).toBeLessThanOrEqual(budget);
  }
});

test("clicking a super-node zooms into its members", async ({ page }) => {
  await ready(page);
  await setSlider(page, 250);
  const status = page.getByTestId("figure-status");
  const before = Number(await status.getAttribute("data-nodes"));
  const canvas = page.getByTestId("graph");
  const targets = JSON.parse((await canvas.getAttribute("data-targets")) ?? "[]") as {
    x: number;
    y: number;
  }[];
  expect(targets.length).toBeGreaterThan(0);
  const t = targets[0];
  if (!t) throw new Error("no target");
  await canvas.click({ position: { x: t.x, y: t.y } });
  await expect(status).toHaveAttribute("data-mode", "zoom");
  expect(Number(await status.getAttribute("data-nodes"))).toBeGreaterThan(before);
  await expect(status).toContainText("zoomed into");
});

test("naming an entity shows its mixed-resolution cut", async ({ page }) => {
  await ready(page);
  const name = await page.locator("#entity-names option").nth(300).getAttribute("value");
  expect(name).toBeTruthy();
  await page.getByTestId("query").fill(`Where does ${name} work?`);
  await page.getByTestId("query").press("Enter");
  const status = page.getByTestId("figure-status");
  await expect(status).toHaveAttribute("data-mode", "query");
  await expect(status).toContainText("mixed cut");
  const yaml = await page.getByTestId("yaml").inputValue();
  expect(yaml.startsWith(`- ${name}:`)).toBe(true);
  await page.getByTestId("reset").click();
  await expect(status).toHaveAttribute("data-mode", "level");
});

test("the demo reads hierarchy.kgt through range requests only", async ({ page }) => {
  const ranges: { range: string; status: number }[] = [];
  page.on("response", async (r) => {
    if (r.url().endsWith("/data/hierarchy.kgt")) {
      ranges.push({ range: (await r.request().allHeaders()).range ?? "", status: r.status() });
    }
  });
  await ready(page);
  const name = await page.locator("#entity-names option").nth(42).getAttribute("value");
  await page.getByTestId("query").fill(`Tell me about ${name}`);
  await page.getByTestId("query").press("Enter");
  await expect(page.getByTestId("figure-status")).toHaveAttribute("data-mode", "query");
  expect(ranges.length).toBeGreaterThan(3);
  for (const r of ranges) {
    expect(r.range).toMatch(/^bytes=\d+-\d+$/);
    expect(r.status).toBe(206);
  }
  expect(ranges[0]?.range).toBe("bytes=0-31");
});

test("axe finds no serious or critical violations", async ({ page }) => {
  await ready(page);
  await expect(page.locator("#recall-chart svg")).toBeVisible();
  const result = await new AxeBuilder({ page }).analyze();
  const bad = result.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  expect(bad.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`)).toEqual([]);
});

test.describe("reduced motion", () => {
  test.use({ reducedMotion: "reduce" });
  test("turns animation off", async ({ page }) => {
    await page.goto("/");
    await expect(page.locator("html")).toHaveAttribute("data-motion", "off");
  });
});

test("the version slider re-runs the cut as of an earlier version", async ({ page }) => {
  await ready(page);
  const version = page.getByTestId("version");
  await expect(version).toBeVisible();
  const max = Number(await version.getAttribute("max"));
  expect(max).toBeGreaterThanOrEqual(2);
  const name = await page.locator("#entity-names option").nth(300).getAttribute("value");
  await page.getByTestId("query").fill(`Where does ${name} work?`);
  await page.getByTestId("query").press("Enter");
  const status = page.getByTestId("figure-status");
  await expect(status).toContainText(`version ${max} `);
  await version.fill("1");
  await expect(status).toContainText("version 1 (seed world)");
  expect((await page.getByTestId("yaml").inputValue()).startsWith(`- ${name}:`)).toBe(true);
});
