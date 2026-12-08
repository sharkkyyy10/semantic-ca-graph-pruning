import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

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
  await page.goto("/");
  await expect(page.getByTestId("figure-status")).toContainText("nodes");
  await page.waitForLoadState("networkidle");
  expect(errors).toEqual([]);
  expect(failed).toEqual([]);
});

test("title starts with the project name", async ({ page }) => {
  await page.goto("/");
  expect(await page.title()).toMatch(/^Semantic CA Graph Pruning/);
});

test("the budget slider changes the node count", async ({ page }) => {
  await page.goto("/");
  const status = page.getByTestId("figure-status");
  await page.getByTestId("budget").fill("0");
  const small = Number(await status.getAttribute("data-nodes"));
  await page.getByTestId("budget").fill("5");
  await expect(status).not.toHaveAttribute("data-nodes", String(small));
  expect(Number(await status.getAttribute("data-nodes"))).toBeGreaterThan(small);
});

test("axe finds no serious or critical violations", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("figure-status")).toContainText("nodes");
  const result = await new AxeBuilder({ page }).analyze();
  const bad = result.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  expect(bad.map((v) => v.id)).toEqual([]);
});

test.describe("reduced motion", () => {
  test.use({ reducedMotion: "reduce" });
  test("turns animation off", async ({ page }) => {
    await page.goto("/");
    await expect(page.locator("html")).toHaveAttribute("data-motion", "off");
  });
});
