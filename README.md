# Model Surgery

**A laptop-first workbench for inspecting, running, measuring and optimizing LLM / SLM model files.**

Model Surgery opens GGUF files and Hugging Face safetensors directories, rebuilds their architecture from real header metadata, visualizes layers and tensors in 2D and 3D, runs GGUF models locally through llama.cpp's `llama-server` with a token-level view of what the runtime reports, puts measured memory and throughput next to its estimates, and drives llama.cpp quantization and conversion with a dry-run plan, explicit confirmation and output validation.

Scanning reads headers only, so inspecting a model needs no PyTorch or CUDA. Tensor *values* are read only when you ask for them: a bounded window of rows from one tensor, decoded exactly as llama.cpp stores it (F32/F16/BF16, Q8_0, Q4_0/1, Q5_0/1, Q2_K–Q6_K, IQ4_NL/XS, and the safetensors scalar types).

**▶ Try it in your browser: [model-surgery.vercel.app](https://model-surgery.vercel.app).** The hosted *browser edition* parses the model in your tab with the File API, reading only the header bytes, so a multi-GB GGUF scans in well under a second. **Nothing is uploaded.** The site's Content-Security-Policy only allows connections back to the site itself and to huggingface.co (for Hub links), and scan history stays in your browser's IndexedDB. It covers inspection, the 2D/3D architecture view, memory estimates, exports and comparison. Running models, measurements and quantization need llama.cpp on your own machine, so use the local app below for those.

**Paste a Hugging Face link** (`https://huggingface.co/Qwen/Qwen3-30B-A3B`, a GGUF repo, or a `/blob/…/model.gguf` file link) and Model Surgery inspects it **without downloading the weights**. It reads only the header bytes over HTTP range requests, so a 30B MoE takes about 5 MiB of traffic. Alongside the full architecture, tensor and memory analysis, it shows what the Hub reports about the repository: downloads, likes, license, base model, tags, gating, file list, model card and every GGUF variant (one click to inspect another). It also cross-checks the Hub's parameter count against the tensors actually read. Gated models work with a read token, which is kept in the tab's memory and sent only to huggingface.co.

| | Browser edition (Vercel) | Local app |
|---|---|---|
| Inspect a Hugging Face link (no download) | ✅ | ✅ |
| Inspect GGUF / safetensors / HF folders | ✅ | ✅ |
| Architecture: 3D computational graph (wiring, simulated execution, tracing), stack view, 2D, tree, graph export | ✅ | ✅ |
| Tensor explorer: shape flow + real values (stats, histogram, heatmap, slicing) | ✅ (file stays local; Hub via range requests) | ✅ (read from disk by the local server) |
| Experiment lab: simulated quantization / pruning on real weights | ✅ | ✅ |
| Memory estimates, device profiles | ✅ | ✅ |
| Benchmarks: import llama-bench JSON/JSONL/CSV, charts, history | ✅ | ✅ (+ save local runs) |
| Local inference (llama-server): token stream, ids, probabilities | — | ✅ |
| Measured throughput and runtime allocations | — | ✅ |
| JSON / CSV / Markdown reports, side-by-side comparison of up to 4 models | ✅ | ✅ |
| History | this browser (IndexedDB) | SQLite |
| Quantize / convert with llama.cpp | — | ✅ |
| Theme (light default / dark / system), keyboard navigation, phone layout | ✅ | ✅ |

| | |
|---|---|
| Backend | Python 3.11+, FastAPI, SQLite (stdlib), a pure-Python GGUF and safetensors header parser |
| Frontend | React 18 + TypeScript + Vite 6, Three.js (lazy-loaded, instanced, rendered on demand) |
| External tools | llama.cpp `llama-server`, `llama-quantize` and `convert_hf_to_gguf.py`, all optional |
| Tests | pytest (backend), Vitest (engine + Python↔TS parity), Playwright on system Chrome (UI) |
| Targets | Windows 11 first. Linux/aarch64 (Jetson Orin Nano) uses the same code |

---

## Features

### 1. Model import
- Pick a **GGUF** file (v2/v3, little- or big-endian, split `-00001-of-0000N` shards) or a **Hugging Face directory** (`config.json` + single or sharded safetensors with `model.safetensors.index.json`), using a path field or the built-in read-only file browser.
- Reads GGUF metadata, architecture, the `general.file_type` quantization label and every tensor descriptor.
- Parses safetensors headers (8-byte length + JSON) without touching tensor bytes.
- **Says plainly what it won't open.** `.bin` / `.pt` / `.ckpt` are Python pickles and are refused, because loading them can run arbitrary code. ONNX, TFLite, HDF5 and similar formats are reported as unsupported, and a `.gguf` file without the GGUF magic bytes is rejected.

### 2. Architecture explorer
- **3D computational graph** (WebGL), built from the model's own tensors and hyperparameters:
  - Operations, not just layers: token embedding, RMSNorm/LayerNorm, Q/K/V projections (or a fused QKV + split), per-head Q/K norms, RoPE, separate K and V caches, QKᵀ/√d with one slab per attention head, softmax, P·V, output projection, residual adds, gate/up → activation → ⊙ → down (or up → act → down), MoE router → top-k → routed experts → weighted sum (+ shared expert), SSM mixers, final norm, lm_head (or tied embedding), logits and sampling.
  - **Wiring with ports and arrows.** Every connection is a real dependency of the layer layout: Q and K converge on the scores, the probabilities and V converge on P·V, gate and up converge before down, and residuals bypass each sublayer on a rail and rejoin at its add. Edges are routed orthogonally and coloured by kind (Q, K, V, residual, tensor).
  - **Honest about provenance.** Model files store weights, not an execution graph. Operations backed by tensors are solid (verified tensors). Operations without weights are translucent. The wiring comes from the standard definition of each recognised layout (pre-norm, parallel attention+MLP, MoE, SSM) and is labelled *inferred*. Unrecognised layers are not wired internally.
  - **Expandable blocks**: double-click (or use the inspector) to expand or collapse a transformer block. Expand all wraps blocks into columns so deep models stay readable.
  - **Modes** on one graph: *Architecture*, *Wiring* (ports and every path emphasised), *Attention* (Q/K/V paths and heads; attention values are not available from a file and are not shown), *Execution*, *Memory* (stored bytes per operation; KV-cache nodes show an estimate at 4,096 tokens) and the earlier *Stack* view.
  - **Simulated execution**: play / pause / resume / restart, step back and forward, speed, timeline. Choose a whole forward pass or token-by-token decode. A deterministic scheduler runs each operation only after all its inputs; packets travel along the actual edges. It is labelled a simulation of dependency order: no values, timings or hardware activity are implied.
  - **Tracing**: highlight everything upstream, downstream or the full path through the selected operation, optionally hiding the rest. Isolate a single block, and its playback then runs only that block's operations.
  - **Inspector** for operations and connections: type (with provenance), output shape, inputs and outputs (clickable), parameters, bytes, quantization formats, the tensors it uses (open in the tensor explorer), the maths it performs, and its execution state during playback.
  - Navigation: orbit, pan, zoom, smooth *Fit selection* / *Fit all*, click to inspect, hover tooltips, ↑/↓ to step layers, search that lights matching operations.
- A **searchable layer tree** (layers → tensors) beside the viewport. Tree, 3D scene, details panel and the 2D view share one selection.
- Selecting a tensor shows its **operation and shape transformation** (e.g. `[T, 1152] × Wᵀ → [T, 256] → [T, 1, 256]`, shared by 4 query heads) and **checks its real shape against the model's metadata** (✓ input width 1,152 matches hidden_size).
- Groups tensors into layer stacks (`blk.N.*`, `model.layers.N.*`, `transformer.h.N.*`, …), classifies them as attention / FFN / MoE experts / router / norm / SSM / embedding / output, and shows a layer-anatomy diagram.
- Detects multimodal models (separate vision/language stacks) and non-uniform or hybrid layer patterns.
- Searchable, sortable, filterable tensor table with name, shape, dtype, element count, byte size and file offset. Filtered CSV export.
- **3D view** (Three.js: orbit, pan, zoom, hover, click to inspect, fit selection / fit all, ↑/↓ to step layers, F/R keys, quality presets) with a **2D view** that is the default and is used automatically when WebGL is unavailable or the 3D view fails. One instanced mesh for all blocks, drawn only when something changes.
- **Search and isolate**: search tensor names/roles/dtypes across the stack (Enter jumps to the first match); toggle component types to ghost the rest; prev/next/go-to-layer navigation.
- **Layer dataflow** for the selected layer, built from a normalized architecture graph: pre-norm and post-norm, residual adds, parallel attention+MLP, SSM and MoE (router → routed experts + shared expert). Residual adds and input/output nodes are marked *illustrative* (they hold no tensors); dimensions carry the provenance of the value they come from; tensors that do not fit a known layout are listed, not forced into a slot. Exportable as `architecture-graph@1` JSON.
- Every value carries a **provenance** label:

  | label | meaning | examples |
  |---|---|---|
  | `verified` | read directly from the file | `qwen2.block_count`, tensor shapes/dtypes, `config.json:num_key_value_heads` |
  | `derived` | computed deterministically from verified values | parameter count, head_dim = hidden / heads, GQA ratio |
  | `inferred` | heuristic | layer grouping & component roles from tensor names, KV heads from `k_proj` width when metadata is missing |

  Mismatches between metadata and tensors (e.g. `block_count` ≠ the number of layers actually present) are reported, not hidden.

### 3. Tensor explorer (real values, on request)
- Pick a tensor: dtype, shape as stored and logical shape, bits per element, file offset, and its operation.
- **Read values** reads a window of whole rows (up to 4M values, ≤ 64 MiB) and decodes it in a **Web Worker**. The UI states beforehand how many bytes will be read and from where (your local file, the local server, or huggingface.co with an HTTP range request pinned to the scanned commit).
- Shows exact statistics for the window (mean, std, min/max, RMS, percentiles, excess kurtosis, zeros, NaN/Inf), a histogram, per-column mean |x| (outlier channels) and per-row L2 norms, and a zoomable/pannable **diverging heatmap** (each pixel shows the largest-magnitude value it covers; zoom in until each value has its own pixel; hover gives the exact element).
- Stacked tensors (e.g. MoE experts) are sliced by their outer index; large matrices by row window.
- Quantized values are labelled as what llama.cpp reconstructs, not the original training weights. Formats that cannot be decoded (IQ1–IQ3 grids, TQ, MXFP4) say so instead of being approximated.
- Decoders are checked against llama.cpp's `gguf-py` reference: always-on tests with seeded blocks for every supported type, and an opt-in run on real files (verified here on Gemma-3-1B Q4_K_M, CodeLlama-7B Q2_K and a Q4_0 model: F32, Q2_K, Q3_K, Q4_0, Q4_K, Q5_0, Q6_K, Q8_0).
- Browser edition: the picked file is kept for the tab only. After a reload you are asked to pick it again (matched by name and exact size); nothing is copied or uploaded.

### 4. Experiment lab (simulation)
- Runs on an in-memory copy of a real tensor window: **quantization** (INT8…INT2, symmetric/asymmetric, per-tensor / per-row / per-block scales) and **pruning** (unstructured magnitude, N:M such as 2:4, structured row pruning).
- Reports relative Frobenius error, SNR, cosine similarity, max error, sparsity, bits per weight including FP16 scale overhead, and an output-error proxy on seeded random inputs (labelled as synthetic, not activations or perplexity). It shows the before/after histogram and an error heatmap.
- Every run is kept with its configuration snapshot in an **experiment history** (this browser). Reset restores the default settings.
- Labelled throughout as a simulation: plain round-to-nearest, not k-quants/GPTQ/AWQ. The model file is opened read-only. Real quantized files come from the Quantize workflow (local app).

### 5. Benchmarks (measured)
- Import `llama-bench -o json | jsonl | csv` output. Rows are validated (model, test size, positive `avg_ts`); anything else is rejected with a reason.
- Shows prefill and decode throughput with ± standard deviation whiskers, latest result per configuration, plus ms/token, settings (backend, GPU layers, threads, KV types, batch) and hardware as llama-bench recorded them. Records can be exported and deleted.
- Local app: generations measured on the Inference page can be saved to the same history.
- Nothing is simulated and no sample data ships with the app. The test fixture is a real llama-bench run, used only by the tests.

### 6. Performance & memory (estimates)
- **Weight storage** for FP32, FP16/BF16, INT8 (Q8_0) and 4-bit (Q4_K_M and Q4_0). The estimator **replays llama.cpp's per-tensor type selection** over the model's real tensor list: block-scale overhead, 1-D tensors kept in F32, fallback types when a row length isn't a multiple of the block size, and higher-precision `output`/`attn_v`/`ffn_down` tensors in K-quant mixes.
  - Validated against a real `qwen2.5-0.5b-instruct-q4_k_m.gguf`: the Q4_K_M replay predicts the type of **all 291 tensors** and the total size **byte-for-byte**, and the Q4_0 plan estimate matched the file llama-quantize actually produced exactly (428,730,208 bytes).
- **Inference memory** is kept separate: weights + KV cache (`layers × tokens × kv_heads × (k_dim + v_dim) × bytes`, with F16/BF16/Q8_0/Q4_0/F32 cache types) + compute buffers (logits, activations, and the attention-score matrix when flash attention is off) + runtime overhead. Each term shows its formula and provenance.
- **Device profiles:** laptop CPU (16 GB), laptop with an 8 GB GPU (with partial-offload `-ngl` estimate), **Jetson Orin Nano 8GB** (desktop and headless), and a custom profile. Each profile lists its assumptions, and the lab shows a fit verdict, headroom and a memory-bandwidth decode ceiling (labelled as a theoretical upper bound).
- Every screen and export labels these figures as **estimates, never measurements**.

### 7. Local inference (local app)

Runs the scanned GGUF with llama.cpp's `llama-server` (detected in `MODEL_SURGERY_LLAMA_CPP_DIR` or on PATH).

- **Load:** pick the context length, GPU offload (auto-fit / CPU only / N layers) and threads. The memory estimate is shown next to the RAM the OS reports as available. If it does not fit, loading is refused unless you explicitly choose *start anyway*. Integrity-failed, changed-since-scan, remote and safetensors models are refused with a reason.
- **Generate:** with the model's chat template or a raw prompt; temperature, top-k, top-p, seed and the number of alternatives are configurable. The output streams token by token. Each token shows its id, and its runtime-reported probability and top-k alternatives are one click away. The prompt is shown exactly as evaluated, as token ids and pieces. Stop works mid-stream.
- **What is shown is what the runtime reports:**
  - llama.cpp's own prompt and decode timings;
  - time to first token, measured as wall clock in Model Surgery and labelled that way;
  - the buffers llama.cpp allocated per device;
  - the OS-reported resident memory of the server.
- **What is not available:** layer-by-layer traces, attention maps and activations. `llama-server` has no API for them, so the UI says so instead of animating anything.
- **Isolation:** the server binds to 127.0.0.1 on a random port with a random API key that never leaves Model Surgery, because llama-server answers cross-origin requests by default. One model is loaded at a time. On Windows it runs in a kill-on-close Job Object, so it cannot outlive Model Surgery even after a crash.

The **Performance** page puts these measurements next to the estimates per component (weights, KV cache, compute buffers) and lists every generation run of the session.

### 8. Quantization workflow
1. **Detects** `llama-quantize` (parses the quantization types *your build* supports from `--help`, the build number from `llama-cli --version`, and `--dry-run` support). It also detects `convert_hf_to_gguf.py` by running its `--help` with the configured Python, which proves its prerequisites import.
2. **Offers only what the tool and input support.** GGUF inputs get `llama-quantize` types. Types that need an importance matrix are disabled, and requantizing an already-quantized model needs an explicit opt-in. HF inputs get the converter's `--outtype` choices and are checked against its supported-model list.
3. **Dry-run plan.** Shows the exact argv, the output path, the size estimate and free disk space, with warnings and blockers. For quantization it can also ask `llama-quantize --dry-run` for the tool's own size figure.
4. **Explicit confirmation.** A single-use, expiring token is returned with the plan, and the job starts only after the user ticks the confirmation and presses Start.
5. **Safe execution.** The tool runs with a fixed argv and no shell. Output goes to a separate directory (never the source's directory), is written as `*.partial`, and existing files are never overwritten. Source files are fingerprinted and must not change between planning and execution. Only one heavy job runs at a time, and jobs can be cancelled.
6. **Validation before success.** Checks the exit status, re-parses the output GGUF, checks tensor-range integrity, confirms the tensor set and element counts are preserved (quantize) or the parameter count is within ±5% (convert), confirms the architecture is preserved, and checks that `general.file_type` matches the requested type. Only then is `*.partial` renamed into place and the output scanned into history. Failed or cancelled outputs are deleted.

### 9. Comparison & reports
- **Side by side** (up to 4 scans): architecture facts with provenance, parameters, KV cache at a chosen context, weight memory as stored vs FP16 / INT8 / 4-bit estimates, bytes-per-layer profiles, and measured throughput from imported benchmarks where it exists (matched by model file name; missing data is labelled, never filled in).
- Exports: JSON (full scan), CSV (tensor table, with spreadsheet formula injection neutralised), and a GitHub-ready **Markdown report** with provenance and estimates labelled.
- **Compare** two scans: architecture, size, quantization, weight/inference estimates, device fit, tensor-level dtype changes (for example `Q5_0 → Q4_0 × 133`). Exportable as Markdown.
- Scan and job **history** stored locally in SQLite.

---

## Quick start (Windows 11)

Prerequisites: Python ≥ 3.11 and Node.js ≥ 18.

```powershell
git clone <this repo> model-surgery; cd model-surgery
.\scripts\setup.ps1                     # venv + backend + frontend build
.\.venv\Scripts\model-surgery serve --open
```

This opens <http://localhost:8765>. You can also run `scripts\setup.ps1` steps by hand:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -e "backend[dev]"
cd frontend; npm ci; npm run build; cd ..
```

### Enable inference and quantization (optional)

Download a llama.cpp release (for example `llama-bXXXX-bin-win-cpu-x64.zip`, or a CUDA build for NVIDIA GPUs), unzip it, and point Model Surgery at the folder containing `llama-server.exe` and `llama-quantize.exe`:

```powershell
.\.venv\Scripts\model-surgery --llama-cpp-dir C:\tools\llamacpp\bin serve
```

For HF → GGUF conversion you also need a llama.cpp **source checkout** and its Python requirements:

```powershell
git clone https://github.com/ggml-org/llama.cpp C:\src\llama.cpp
py -3.11 -m venv C:\src\llama.cpp\.venv
C:\src\llama.cpp\.venv\Scripts\pip install -r C:\src\llama.cpp\requirements\requirements-convert_hf_to_gguf.txt
.\.venv\Scripts\model-surgery --llama-cpp-dir C:\tools\llamacpp\bin `
    --convert-script C:\src\llama.cpp\convert_hf_to_gguf.py `
    --convert-python C:\src\llama.cpp\.venv\Scripts\python.exe serve
```

See [`.env.example`](.env.example) for every setting. These settings can also be given as environment variables (`MODEL_SURGERY_LLAMA_CPP_DIR`, `MODEL_SURGERY_CONVERT_SCRIPT`, `MODEL_SURGERY_CONVERT_PYTHON`, `MODEL_SURGERY_OUTPUT_DIR`, `MODEL_SURGERY_ALLOWED_ROOTS`) or as keys in `~/.model_surgery/config.json`:

```json
{
  "llama_cpp_bin_dir": "C:/tools/llamacpp/bin",
  "convert_script": "C:/src/llama.cpp/convert_hf_to_gguf.py",
  "convert_python": "C:/src/llama.cpp/.venv/Scripts/python.exe",
  "allowed_roots": ["D:/models"]
}
```

Tool paths are **server-side configuration only**. No API endpoint accepts an executable path, command or tool argument.

### Command line

```text
model-surgery inspect <path> [--format summary|json|markdown]   # scan without the UI
model-surgery tools                                              # show detected tooling
model-surgery serve [--host 127.0.0.1] [--port 8765] [--open]
```

---

## Jetson Orin Nano 8GB

The backend is pure Python with three dependencies (FastAPI, Uvicorn, Pydantic), so it runs unchanged on aarch64.

```bash
# JetPack 6 ships Python 3.10; install 3.11+ (e.g. via uv or deadsnakes)
uv venv --python 3.11 .venv && source .venv/bin/activate
pip install -e backend
# build the frontend on any machine and copy frontend/dist, or build on-device with Node 18+
cmake -B build -DGGML_CUDA=ON && cmake --build build -j4 --target llama-quantize llama-server   # in llama.cpp
model-surgery --llama-cpp-dir ~/llama.cpp/build/bin serve
```

The memory lab includes Jetson Orin Nano 8GB profiles: 7.4 GiB visible unified memory, with ~1.8 GiB reserved for the GNOME desktop or ~0.8 GiB headless, a ~350 MB CUDA context, and 68 GB/s bandwidth (102 GB/s in JetPack 6.2 "Super" MAXN mode). These are planning assumptions. Measure with `tegrastats` on your unit.

To reach the UI from another machine, prefer an SSH tunnel (`ssh -L 8765:localhost:8765 jetson`) over `--host 0.0.0.0 --allow-remote`. The app has **no authentication**.

---

## Security model

| Threat | Mitigation |
|---|---|
| Malicious model file | Never executed or deserialised. Pickle formats refused. GGUF/safetensors headers parsed with hard limits on counts, string/array lengths, dims and alignment. Every offset/size is bounds-checked against the real file size, and overlaps are detected. Duplicate keys are rejected. Metadata is rendered as plain text. |
| Path traversal via shard index | Shard names from `model.safetensors.index.json` must be plain sibling filenames that resolve inside the model directory. |
| Local inference server | `llama-server` binds to 127.0.0.1 on a random port and requires a random per-session API key, so other websites and local processes cannot use it. One instance, stopped on unload/exit, and killed by the OS with Model Surgery on Windows (Job Object). |
| Converter running model code | Conversion is **blocked** if the HF directory contains `*.py` files or `auto_map`, because `convert_hf_to_gguf.py` may use `trust_remote_code`. |
| Shell injection | No shell anywhere. Executables come from server config, their basenames are allowlisted, and argv is built from validated values. |
| Accidental data loss | Output dir must differ from the source dir, nothing is overwritten, work happens in `*.partial`, and the source is fingerprinted before execution. |
| Other websites calling the local API | Host-header allowlist (DNS rebinding), a required `X-Model-Surgery` header on state-changing requests (forces a CORS preflight that is never granted), no CORS headers, and a strict CSP plus `X-Frame-Options: DENY` on the UI. Anything that starts a subprocess is a POST. Binds to 127.0.0.1 unless `--allow-remote`. |
| Imported Hub scans | Only `hf://` scans; body size checked before reading; ids assigned by the server so an import can never overwrite a local scan. |
| Untrusted values in exports | CSV cells beginning with `= + - @` are prefixed. Markdown escapes `|` and `<`/`>`. |

---

## Development

```powershell
cd backend;  ..\.venv\Scripts\python -m pytest     # 183 tests (+1 opt-in real-model test)
cd frontend; npm run dev                           # Vite on :5173, proxies /api to :8765
             npm run dev:browser                   # browser edition (no backend needed)
             npm run typecheck                     # app + tests
             npm test                              # Vitest: engine tests + Python↔TS parity (needs ../.venv)
             npm run test:e2e                      # builds both editions, Playwright on installed Google Chrome
             npm run build                         # production build (local edition)
```

Optional real-model runs: `MODEL_SURGERY_TEST_GGUF=C:\path\to\model.gguf` (pytest; with `GGUF_PY=<llama.cpp>/gguf-py GGUF_PY_PYTHON=<python with numpy>` the Vitest decoder parity suite also compares real tensors with gguf-py), and `E2E_LLAMA_CPP_DIR=C:\tools\llamacpp\bin E2E_GGUF=C:\path\to\small.gguf` (Playwright: loads the model, streams, stops, checks measurements). Unit tests use small synthetic files and never download a model. Results of the latest full run are in [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md).

> npm note: npm 11.5 crashes when *adding or upgrading* `vitest` (an optional-peer cycle). Use `npm install -D vitest@<v> --legacy-peer-deps`; `npm ci` and Vercel builds are unaffected.

### Browser edition

`frontend/src/engine/` is a TypeScript port of the Python engine (GGUF/safetensors/HF readers, architecture reconstruction, memory estimator, reports). `npm run build:browser` (Vite mode `browser`) swaps the HTTP API client for this in-page engine and writes `frontend/dist-browser/`, which is what `vercel.json` deploys. `npm run dev:browser` serves it locally.

The port was checked against the Python engine on real GGUFs (including llama.cpp-produced Q4_0 and Q4_K_M files), on HF folders (sharded, GPTQ, multimodal), and on deliberately corrupt files. Scan results, integrity errors and all memory-estimate scenarios match field for field. The one known difference is that JavaScript cannot distinguish `10000.0` from `10000` in `config.json`.

The test suite includes synthetic and deliberately corrupted GGUF and safetensors files (truncated, oversized counts, misaligned or overlapping offsets, unknown types, duplicate keys, path traversal), along with a fake `llama-quantize` that exercises success, tool failure, unreadable output, wrong output type, cancellation, concurrency limits, confirmation tokens and source-change detection.

### Layout

```text
backend/model_surgery/
  formats/gguf.py, safetensors_reader.py, hf.py, ggml_types.py   # untrusted-input parsers
  scanner.py        # path -> ScanResult (facts with provenance)
  architecture.py   # tensor-name -> layer/component reconstruction
  memory.py, devices.py
  tooling.py, jobs.py   # llama.cpp detection, plan/confirm/run/validate
  reports.py, history.py, api.py, cli.py
  runtime.py, system.py   # llama-server lifecycle/streaming/measurements; OS memory readings
frontend/src/engine/       # TypeScript port of the engine (browser edition) + graph.ts (architecture graph)
                           # tensordata.ts (decoders, row windows, stats), tensorwork.ts + tensor.worker.ts,
                           # opgraph.ts (operation graph), oplayout.ts (layout/routing), schedule.ts (playback order),
                           # experiments.ts, shapeflow.ts, benchmarks.ts, filestore.ts
frontend/src/components/   # Import, Overview, Architecture (2D/3D/focus, tree, dataflow), Tensors (+ value inspector), Experiments, Benchmarks, Metadata, Inference,
                           # Performance (MemoryLab + MeasuredPanel), Quantize, Reports, History, Settings
frontend/e2e/              # Playwright tests for both editions
docs/                      # INITIAL_AUDIT, IMPLEMENTATION_REPORT, TEST_REPORT, ARCHITECTURE
```

## Deploying the browser edition to Vercel

`vercel.json` is already set up: `cd frontend && npm ci`, then `npm run build:browser`, which serves `frontend/dist-browser`. It needs no environment variables or secrets and has no serverless functions. The Content-Security-Policy allows only the site itself (including the decoding worker) and huggingface.co.

```powershell
npm i -g vercel
vercel           # first time: link the project (root directory = repository root)
vercel --prod
```

Or connect the GitHub repository in the Vercel dashboard. The settings come from `vercel.json`.

## Known limitations
- Tensor value views cover a window of rows (≤ 4M values) at a time. Statistics on a partial window are labelled as describing that window only.
- The browser edition cannot read big-endian GGUF values. IQ1/IQ2/IQ3, TQ and MXFP4 tensors are inspected but not decoded.
- Experiment-lab quantizers are simple round-to-nearest. Their error is an upper bound on what calibrated methods achieve, and the output-error figure uses random inputs, not real activations.
- Benchmark, experiment and preference records live in the browser's local storage. Clearing site data removes them, and they are not synced.

- Memory figures are estimates. The compute-buffer term is a heuristic (on CUDA, llama.cpp reserves several times more), and sliding-window attention, MLA KV compression and recurrent-state memory are reported as caveats rather than modelled. With a model loaded, the Performance page shows how far off they are on your machine.
- Inference shows what llama-server exposes: tokens, ids, probabilities, timings and allocations. It cannot show per-layer execution, attention maps or activations.
- On Linux/Jetson, a hard kill (`SIGKILL`) of Model Surgery can leave `llama-server` running. Normal exit and Ctrl+C stop it, and on Windows the OS kills it. Under systemd, use `KillMode=control-group`.
- Generation measurements are kept for the server session only.
- Per-tensor type replay covers llama.cpp's common presets (Q8_0, Q4_0/1, Q5_0/1, K-quants and their _S/_M/_L mixes). IQ-type mixes are approximated by their base type.
- Split (multi-file) GGUF inputs can be inspected but not quantized through the workflow. imatrix-based quantization is not offered.
- Packed GPTQ/AWQ/bitsandbytes checkpoints are inspected, but conversion is blocked and their parameter count is estimated from config.
- Architecture roles come from naming conventions. Unfamiliar architectures show tensors as `other` rather than guessing.

## License

MIT
