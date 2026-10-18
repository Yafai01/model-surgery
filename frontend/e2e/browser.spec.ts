// Browser edition (the hosted site): everything runs in the page; files are read with the File API.
// Served by `vite preview`, which applies the production Content-Security-Policy from vercel.json.
import { expect, test } from "@playwright/test";
import { resolve } from "node:path";
import { f32Pattern } from "../src/test/fixtures";
import { fixture, garbage, watchErrors } from "./helpers";

const tiny = fixture("tiny-llama.gguf", { nLayers: 6 });
const valued = fixture("valued-llama.gguf", { nLayers: 2, wtype: "F32", ftype: 0 }, (name, _dtype, n) => f32Pattern(name, n));
const benchJson = resolve("src/test/llama-bench-gemma3-1b.json");

test("starts in the light theme with model-dependent pages disabled", async ({ page }) => {
  const w = watchErrors(page);
  await page.goto("/");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
  const nav = page.getByRole("navigation", { name: "Main", exact: true });
  await expect(nav.getByRole("button", { name: "Architecture" })).toBeDisabled();
  await expect(nav.getByRole("button", { name: "Settings" })).toBeEnabled();
  w.assertClean();
});

test("imports a GGUF, explores the architecture in 2D and 3D, and searches tensors", async ({ page }) => {
  const w = watchErrors(page);
  await page.goto("/");
  await page.locator('input[type="file"]').first().setInputFiles(tiny);
  await expect(page.locator(".topbar-title")).toHaveText("tiny-llama");
  await expect(page.getByText("integrity ok")).toBeVisible();

  const nav = page.getByRole("navigation", { name: "Main", exact: true });
  await nav.getByRole("button", { name: "Architecture" }).click();
  await expect(page.getByRole("heading", { name: "Architecture explorer" })).toBeVisible();
  await expect(page.locator(".canvas-3d canvas")).toBeVisible(); // 3D is the default where WebGL works
  await page.getByRole("radio", { name: "2D" }).click();
  await expect(page.locator(".layer-row:not(.global-row)")).toHaveCount(6);

  // search + jump to the first match
  await page.getByLabel("Search tensors").fill("blk.4.attn_k");
  await expect(page.getByRole("status").filter({ hasText: "tensor(s)" })).toHaveText(/1 tensor\(s\) in 1 layer\(s\)/);
  await page.getByLabel("Search tensors").press("Enter");
  await expect(page.locator(".details-panel h3").first()).toHaveText("blk.4");
  await expect(page.locator(".layer-row.match-row")).toHaveCount(1);

  // layer navigation by button and keyboard
  await page.getByRole("button", { name: "Next layer" }).click();
  await expect(page.locator(".details-panel h3").first()).toHaveText("blk.5");
  await page.locator(".layer-row.selected").focus();
  await page.keyboard.press("ArrowUp");
  await expect(page.locator(".details-panel h3").first()).toHaveText("blk.4");

  // dataflow for the selected layer, with illustrative residual nodes
  await expect(page.getByRole("heading", { name: /Layer 4 dataflow/ })).toBeVisible();
  await expect(page.locator(".flow-node.illustrative").first()).toBeVisible();

  // 3D: renders, fit/reset work, keyboard and selection stay in sync, orbit drag does not select
  await page.getByRole("radio", { name: "3D" }).click();
  const canvas = page.locator(".canvas-3d canvas");
  await expect(canvas).toBeVisible();
  await page.getByRole("button", { name: "Fit selection" }).click();
  await page.getByRole("button", { name: "Fit all / reset" }).click();
  await page.locator(".canvas-3d").focus();
  await page.keyboard.press("ArrowDown");
  await expect(page.locator(".details-panel h3").first()).toHaveText("blk.5");
  const box = (await canvas.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width / 2 + 80, box.y + box.height / 2 + 20, { steps: 5 });
  await page.mouse.up();
  await expect(page.locator(".details-panel h3").first()).toHaveText("blk.5");
  await expect(page.locator(".label-3d").first()).toBeAttached();

  // isolate a component, then back to 2D (3D unmounts and disposes its context)
  await page.getByRole("button", { name: "attention", exact: true, pressed: true }).click();
  await expect(page.getByRole("button", { name: "attention", exact: true, pressed: false })).toBeVisible();
  await page.getByRole("radio", { name: "2D" }).click();
  await expect(canvas).toHaveCount(0);
  w.assertClean();
});

test("the architecture graph export is JSON with provenance", async ({ page }) => {
  await page.goto("/");
  await page.locator('input[type="file"]').first().setInputFiles(tiny);
  await page.getByRole("navigation", { name: "Main", exact: true }).getByRole("button", { name: "Architecture" }).click();
  const [dl] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: /Graph JSON/ }).click()]);
  const chunks: Buffer[] = [];
  for await (const c of await dl.createReadStream()) chunks.push(c as Buffer);
  const graph = JSON.parse(Buffer.concat(chunks).toString("utf8"));
  expect(graph.schema).toBe("model-surgery/architecture-graph@1");
  expect(graph.layers).toHaveLength(6);
  expect(graph.layers[0].nodes.find((n: { kind: string }) => n.kind === "residual_add").illustrative).toBe(true);
});

test("malformed and unsupported files produce honest errors", async ({ page }) => {
  const w = watchErrors(page);
  await page.goto("/");
  await page.locator('input[type="file"]').first().setInputFiles(garbage("broken.gguf"));
  await expect(page.getByRole("alert")).toContainText(/GGUF magic/);
  await page.locator('input[type="file"]').first().setInputFiles(garbage("weights.bin"));
  await expect(page.getByRole("alert")).toContainText(/pickle/i);
  w.assertClean();
});

test("inference is honestly unavailable in the browser edition", async ({ page }) => {
  await page.goto("/");
  await page.locator('input[type="file"]').first().setInputFiles(tiny);
  await page.getByRole("navigation", { name: "Main", exact: true }).getByRole("button", { name: "Inference" }).click();
  await expect(page.getByText("No runtime available.")).toBeVisible();
  await expect(page.getByText(/cannot execute GGUF or safetensors/)).toBeVisible();
  await expect(page.locator(".cap.on")).toHaveCount(0);
});

test("core workflows make no requests outside the page's origin", async ({ page }) => {
  const external: string[] = [];
  await page.route("**/*", (route) => {
    const u = new URL(route.request().url());
    if (u.hostname !== "127.0.0.1") {
      external.push(u.href);
      return route.abort();
    }
    return route.continue();
  });
  const w = watchErrors(page);
  await page.goto("/");
  await page.locator('input[type="file"]').first().setInputFiles(tiny);
  const nav = page.getByRole("navigation", { name: "Main", exact: true });
  for (const name of ["Architecture", "Tensors", "Metadata", "Memory", "Compare & export", "Experiments", "Benchmarks", "History", "Settings", "Overview"]) {
    await nav.getByRole("button", { name, exact: true }).click();
    await expect(page.locator(".content")).not.toBeEmpty();
  }
  await nav.getByRole("button", { name: "Architecture" }).click();
  await expect(page.locator(".canvas-3d canvas")).toBeVisible();
  await page.getByRole("radio", { name: "Execution" }).click();
  await expect(page.locator(".canvas-3d canvas")).toBeVisible();
  expect(external).toEqual([]);
  w.assertClean();
});

test("phone-width layout has working navigation and no horizontal scroll", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await expect(page.locator(".sidebar")).toBeHidden();
  const mnav = page.getByRole("navigation", { name: "Main (compact)" });
  await expect(mnav).toBeVisible();
  await page.locator('input[type="file"]').first().setInputFiles(tiny);
  await mnav.getByRole("button", { name: "Architecture" }).click();
  await expect(page.getByRole("heading", { name: "Architecture explorer" })).toBeVisible();
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(overflow).toBeLessThanOrEqual(1);
});

test("theme preference applies and persists", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("navigation", { name: "Main", exact: true }).getByRole("button", { name: "Settings" }).click();
  await page.getByLabel("Theme").selectOption("dark");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
});

test("computational graph: wiring, inspector, tracing, expand/collapse and simulated playback", async ({ page }) => {
  const w = watchErrors(page);
  await page.goto("/");
  await page.locator('input[type="file"]').first().setInputFiles(tiny);
  await page.getByRole("navigation", { name: "Main", exact: true }).getByRole("button", { name: "Architecture" }).click();
  await expect(page.locator(".canvas-3d canvas")).toBeVisible();
  await expect(page.getByRole("radio", { name: "Architecture", checked: true })).toBeVisible();
  const details = page.locator(".details-panel");

  // the first block starts expanded; its operations are listed in dataflow order
  await expect(details.locator("h3").first()).toHaveText("blk.0");
  await expect(details).toContainText("Operations in dataflow order");

  // follow the attention wiring through the inspector: Q proj -> RoPE -> scores (which reads the K cache)
  await details.getByRole("button", { name: "Query projection" }).click();
  await expect(details.locator("h3").first()).toHaveText("Query projection");
  await expect(details).toContainText("Pre-attention norm");
  await details.getByRole("button", { name: "RoPE on Q" }).click();
  await details.getByRole("button", { name: /Attention scores/ }).click();
  await expect(details.locator("h3").first()).toHaveText(/Attention scores/);
  await expect(details).toContainText("K cache (append)");
  await expect(details).toContainText("Softmax over keys");
  await expect(details).toContainText("architecture definition");

  // a connection can be selected and inspected
  await details.getByRole("button", { name: "k", exact: true }).click();
  await expect(details.locator("h3").first()).toHaveText("Connection");
  await expect(details).toContainText("K cache (append)");

  // tracing needs a selected operation; it can hide everything unrelated
  await details.getByRole("button", { name: /Attention scores/ }).click();
  await page.getByRole("radio", { name: "Upstream" }).click();
  await page.getByLabel("hide unrelated").check();
  await page.getByRole("radio", { name: "No trace" }).click();

  // selecting a tensor in the tree selects the operation that owns it
  await page.locator(".tree-head .tree-row", { hasText: "blk.3" }).click();
  await expect(details.locator("h3").first()).toHaveText("blk.3");
  await page.getByTitle("blk.3.attn_k.weight").click();
  await expect(details.locator("h3").first()).toHaveText("Key projection");

  // collapse and expand a block
  await details.getByRole("button", { name: /Collapse blk\.3/ }).click();
  await expect(details.locator("h3").first()).toHaveText(/blk\.3 \(\d+ operations\)/);
  await details.getByRole("button", { name: /Expand block/ }).click();
  await expect(page.getByRole("heading", { name: /6 blocks, 1 expanded/ })).toBeVisible();

  // simulated execution: step, play, pause; never presented as real inference
  await page.getByRole("radio", { name: "Execution" }).click();
  await expect(page.getByText(/Simulated dependency order only/)).toBeVisible();
  const status = page.locator(".exec-status");
  await expect(status).toContainText("step 1 /");
  await page.getByRole("button", { name: "Step forward" }).click();
  await expect(status).toContainText("step 2 /");
  await expect(status).toContainText("executing: embedding");
  await page.getByRole("button", { name: "Step back" }).click();
  await expect(status).toContainText("step 1 /");
  await page.getByRole("button", { name: "Play" }).click();
  await expect(status).not.toContainText("step 1 /");
  await page.getByRole("button", { name: "Pause" }).click();
  await page.getByLabel("Playback mode").selectOption("tokens");
  await expect(status).toContainText("token 1 of 3");

  // isolate one block: playback runs only its operations
  await page.getByRole("button", { name: "Isolate block" }).click();
  await expect(page.getByRole("heading", { name: /blk\.3 .* isolated/ })).toBeVisible();
  await page.getByRole("button", { name: "Show whole model" }).click();

  // keyboard: arrow keys step layers from the canvas
  await page.getByRole("radio", { name: "Wiring" }).click();
  await page.locator(".canvas-3d").focus();
  await page.keyboard.press("ArrowDown");
  await expect(details.locator("h3").first()).toHaveText("blk.4");
  await page.getByRole("button", { name: "Expand all" }).click();
  await expect(page.getByRole("heading", { name: /6 blocks, 6 expanded/ })).toBeVisible();
  await page.getByRole("radio", { name: "Stack" }).click();
  await expect(page.locator(".canvas-3d canvas")).toBeVisible();
  w.assertClean();
});

test("reads real tensor values, runs an experiment, and re-attaches the file after a reload", async ({ page }) => {
  const w = watchErrors(page);
  await page.goto("/");
  await page.locator('input[type="file"]').first().setInputFiles(valued);
  const nav = page.getByRole("navigation", { name: "Main", exact: true });
  await nav.getByRole("button", { name: "Tensors" }).click();
  await page.getByLabel("Search tensors").fill("blk.0.attn_q");
  await page.getByRole("cell", { name: "blk.0.attn_q.weight" }).click();
  await expect(page.getByText("Query projection")).toBeVisible();
  await page.getByRole("button", { name: /Read all values/ }).click();
  await expect(page.getByText("read from file")).toBeVisible();

  // the statistics are those of the bytes in the file
  const v = new Float32Array(f32Pattern("blk.0.attn_q.weight", 64 * 64 * 4).buffer);
  const max = Math.max(...v);
  await expect(page.locator(".stats-grid").first()).toContainText(`max${Number(max.toPrecision(4))}`);
  await expect(page.locator(".heatmap canvas")).toBeVisible();
  await page.locator(".heatmap").focus();
  await page.keyboard.press("+");
  await expect(page.getByText(/one value per pixel or more|values per pixel/)).toBeVisible();

  // experiment on the same tensor
  await page.getByRole("button", { name: /Experiment on this tensor/ }).click();
  await expect(page.getByRole("heading", { name: "Experiment lab" })).toBeVisible();
  await page.getByRole("button", { name: "Read values" }).click();
  await expect(page.getByText("read from file")).toBeVisible();
  await page.getByRole("button", { name: "Run experiment" }).click();
  await expect(page.getByText("INT4 symmetric per-block(32), round-to-nearest").first()).toBeVisible();
  await expect(page.locator(".stats-grid").first()).toContainText("Bits per weight4.500");
  await page.getByRole("button", { name: "Reset settings" }).click();
  await expect(page.getByText("No result yet")).toBeVisible();

  // after a reload the browser no longer holds the file: it asks for it, then reads again
  await page.reload();
  await nav.getByRole("button", { name: "History" }).click();
  await page.getByRole("button", { name: "Open", exact: true }).first().click();
  await nav.getByRole("button", { name: "Tensors" }).click();
  await page.getByLabel("Search tensors").fill("blk.0.attn_q");
  await page.getByRole("cell", { name: "blk.0.attn_q.weight" }).click();
  await page.getByRole("button", { name: /Read all values/ }).click();
  await expect(page.getByText("Model file needed:")).toBeVisible();
  await page.locator(".callout input[type=file]").setInputFiles(valued);
  await expect(page.getByText("read from file")).toBeVisible();

  // the experiment history survived the reload
  await nav.getByRole("button", { name: "Experiments" }).click();
  await expect(page.locator("tbody tr")).toHaveCount(1);
  w.assertClean();
});

test("imports real llama-bench output and rejects other files", async ({ page }) => {
  const w = watchErrors(page);
  await page.goto("/");
  await page.getByRole("navigation", { name: "Main", exact: true }).getByRole("button", { name: "Benchmarks" }).click();
  await expect(page.getByText("No benchmark results yet")).toBeVisible();
  await page.locator('input[type="file"]').setInputFiles(benchJson);
  await expect(page.getByRole("heading", { name: "Token generation (decode)" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Prompt processing (prefill)" })).toBeVisible();
  await expect(page.getByRole("cell", { name: /2619\.69/ })).toBeVisible();
  await expect(page.getByText("NVIDIA GeForce RTX 2050").first()).toBeVisible();
  await page.locator('input[type="file"]').setInputFiles(garbage("notes.csv"));
  await expect(page.getByRole("alert")).toContainText(/unrecognised format/);
  w.assertClean();
});

test("compares two models side by side", async ({ page }) => {
  const w = watchErrors(page);
  await page.goto("/");
  await page.locator('input[type="file"]').first().setInputFiles(tiny);
  await expect(page.locator(".topbar-title")).toHaveText("tiny-llama");
  const nav = page.getByRole("navigation", { name: "Main", exact: true });
  await nav.getByRole("button", { name: "Import" }).click();
  await page.locator('input[type="file"]').first().setInputFiles(fixture("other.gguf", { nLayers: 3, wtype: "Q8_0", ftype: 7 }));
  await expect(page.locator(".topbar-title")).toHaveText("tiny-llama");
  await nav.getByRole("button", { name: "Compare & export" }).click();
  await expect(page.getByRole("heading", { name: "Side by side" })).toBeVisible();
  await expect(page.getByText("Weight memory by precision")).toBeVisible();
  await expect(page.locator(".layer-profiles svg")).toHaveCount(2);
  w.assertClean();
});
