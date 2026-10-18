// Manual visual check (not part of the test suite): node e2e/shots.mjs <model.gguf> <outDir>
// Expects `npx vite preview --mode browser --outDir dist-browser --port 4180` to be running.
import { chromium } from "@playwright/test";

const [model, out] = process.argv.slice(2);
const browser = await chromium.launch({ channel: "chrome" });
const page = await browser.newPage({ viewport: { width: 1600, height: 1050 } });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
await page.goto("http://127.0.0.1:4180/");
await page.locator('input[type="file"]').first().setInputFiles(model);
await page.locator(".topbar-title").waitFor();
const nav = page.getByRole("navigation", { name: "Main", exact: true });
const shot = async (name) => {
  await page.waitForTimeout(700);
  await page.screenshot({ path: `${out}/${name}.png` });
};
await nav.getByRole("button", { name: "Architecture" }).click();
await page.locator(".canvas-3d canvas").waitFor();
await page.evaluate(() => document.querySelector(".content").scrollTo(0, 230));
await shot("g1-architecture");
await page.getByRole("button", { name: "Fit selection" }).click();
await shot("g2-block-expanded");
await page.getByRole("radio", { name: "Wiring" }).click();
await shot("g3-wiring");
await page.getByRole("radio", { name: "Attention" }).click();
await shot("g4-attention");
await page.getByRole("radio", { name: "Memory" }).click();
await shot("g5-memory");
await page.getByRole("radio", { name: "Execution" }).click();
await page.getByRole("button", { name: "Play" }).click();
// frame pacing while the simulation plays
const frames = await page.evaluate(
  () =>
    new Promise((resolve) => {
      const ts = [];
      const f = (t) => {
        ts.push(t);
        if (ts.length < 120) requestAnimationFrame(f);
        else resolve(ts);
      };
      requestAnimationFrame(f);
    }),
);
const gaps = frames.slice(1).map((t, i) => t - frames[i]).sort((a, b) => a - b);
console.log(`frame time while playing: median ${gaps[gaps.length >> 1].toFixed(1)} ms, p95 ${gaps[Math.floor(gaps.length * 0.95)].toFixed(1)} ms`);
await page.waitForTimeout(1500);
await page.getByRole("button", { name: "Pause" }).click();
await shot("g6-execution");
// select an operation through the tree and trace its dependencies
await page.getByRole("radio", { name: "Architecture" }).click();
await page.getByTitle(/blk\.0\.attn_v\.weight/).click();
await page.getByRole("radio", { name: "Downstream" }).click();
await shot("g7-trace-down");
await page.getByRole("radio", { name: "Full path" }).click();
await page.getByLabel("hide unrelated").check();
await shot("g8-path-hidden");
await page.getByLabel("hide unrelated").uncheck();
await page.getByRole("radio", { name: "No trace" }).click();
await page.getByRole("button", { name: "Isolate block" }).click();
await page.getByRole("radio", { name: "Execution" }).click();
await page.getByRole("button", { name: "Step forward" }).click();
await page.getByRole("button", { name: "Step forward" }).click();
await page.getByRole("button", { name: "Step forward" }).click();
await shot("g9-isolated-exec");
await page.getByRole("button", { name: "Show whole model" }).click();
await page.getByRole("radio", { name: "Architecture" }).click();
await page.getByRole("button", { name: "Expand all" }).click();
await page.getByRole("button", { name: "Fit all / reset" }).click();
await shot("g10-expand-all");
console.log(errors.length ? `ERRORS:\n${errors.join("\n")}` : "no page errors");
await browser.close();
