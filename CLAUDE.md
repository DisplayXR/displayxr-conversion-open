# CLAUDE.md

Guidance for Claude Code (claude.ai/code) when working in this repository.

## What this repo is

The **DisplayXR open-model conversion provider** (`DisplayXR-OpenConversion`, id
`open-conversion`, ProbeOrder 200): the conversion provider every DisplayXR box gets without a
vendor module (ADR-053, runtime roadmap `docs/roadmap/conversion-providers.md` §9 P4). Two
depth capabilities — `DEPTH_VIDEO` (temporal, a small streaming video-depth model) and
`DEPTH_MONO` (a small still-depth model) — run through ONNX Runtime (DirectML on Windows, Core ML
on macOS for the models whose pack variant lists `coreml`, CPU everywhere). The runtime composes
views from them; this repo never declares `VIEWS_*`. A third, `SPLATS_MONO` (ADR-057, job lane:
photo → 3DGS PLY or SOG v2 with a camera block), serves whatever model a pack names for `splats-mono` (none in the default
pack; a research-only model is its own pack) on the backend `src/oc_rank.c` ranks (a pure
function, unit-tested by `tests/rank_test.c`): ONNX Runtime + DirectML on a discrete non-Intel
GPU (Windows; full or fp16 model), else OpenVINO's GPU device only when it is an Intel Arc /
Xe-class GPU (Linux x86_64 and Windows x64; decided once OpenVINO has listed its devices), else
OpenVINO's CPU device, else ONNX Runtime's CPU EP; explicit `EP` / `OV_DEVICE` / `MODEL` win, and
one stderr line says what it resolved to and why. A failure of the fp16 model of its own (load,
output type) drops only that model (DirectML keeps full with ≥ 9 GB); any other DirectML failure
drops DirectML. On Windows OpenVINO's GPU device is never picked provisionally unless a DXGI
adapter is an Intel GPU outside the UHD / HD Graphics class (`oc_rank_dxgi_rules_out_ov_gpu`). Setting `MODEL` (`auto` | `full` | `int4`) picks
between the pack's full model (`defaults["splats-mono"].high`) and its small one (`.low`):
`auto` = full when the bound backend is a GPU (OpenVINO GPU, DirectML with ≥ 9 GB VRAM, Core ML)
and the OS reports ≥ 15 GiB of RAM (a "16 GB" machine), else int4; on DirectML the pack's fp16 model
(`defaults["splats-mono"].medium`, DirectML variant only, `MODEL=fp16`) comes first when its blob is
in the store and the adapter has ≥ 6 GB (`oc_rank_auto_model`) — and only among the models whose
blobs are in the store (`pick_splat_model_locked`, re-picked at every warm). Setting `DIAG_PROFILE=1`
logs ONNX Runtime's node placement, runs each splat job twice and writes a profile JSON with a
top-10 operator line (`src/oc_profile.{c,h}`, pure parsers unit-tested by `tests/profile_test.c`);
every DirectML splat job logs DXGI memory use and budget.

**Public repository.** No internal data anywhere (code, comments, commit messages, docs): no
dataset names or paths, no internal measurements, no vendor-module internals, no product or
title names. Models are named by their upstream project names only.

**Open only.** No proprietary or private dependency at build time. ONNX Runtime (MIT), the
DirectML redistributable and OpenVINO (Apache-2.0) are fetched as pinned, hash-checked release
archives; nothing is committed. Never commit a model blob, and never reference a third-party
re-upload of a model (exports are built from the official checkpoint by our own script).

## Layout

- `src/open_conversion.c` — negotiate + the vtable: probe (settings, ONNX Runtime, the pack,
  the execution provider), describe, readiness, warm (store resolve / request → session →
  warm-up inference, DirectML / Core ML → CPU fallback), the stream lane and the `DEPTH_MONO` job lane.
- `src/oc_ort.{c,h}` — ONNX Runtime loaded at run time by absolute path (`OrtGetApiBase` only),
  sessions, the single-image run and the temporal run (IoBinding; the cache stays on device).
- `src/oc_ov.{c,h}` — OpenVINO loaded at run time by absolute path through its C API (Linux: each
  library mapped in dependency order), the compiled-model cache, named-tensor runs with cancel.
- `src/oc_rank.{c,h}` — the splat capability's backend ranking (DXGI adapters + OpenVINO GPU
  devices + settings → backend, adapter / device, model), a pure function; `oc_dxgi_list_adapters`
  (oc_ort.c) and `oc_ov_list_gpus` (oc_ov.c) feed it.
- `src/oc_profile.{c,h}` — `DIAG_PROFILE`: parses ONNX Runtime's node placement report and its
  profiling JSON (pure functions, `tests/profile_test.c`).
- `src/oc_splat.{c,h}` — the splat capability's CPU work: the antialiased resample into the
  model's grid, the unprojection + covariance re-diagonalisation into 3DGS rows, the PLY writer, the
  nearest-clump focus (`oc_splat_nearest_clump`, the DisplayXR Gallery's rule, ported exactly).
- `src/oc_sog.{c,h}` — the SOG v2 writer (stored ZIP, lossless WebP planes via libwebp, Morton order,
  256-entry codebooks) and the mono camera block. Spec: `docs/sog-camera-block.md` (container, block
  schema, the focus rule, how a viewer renders it); change it only together with the DisplayXR
  Gallery's online SOG generator. `cmake/LibWebP.cmake` — libwebp 1.5.0, pinned + hash-checked,
  compiled from source into the provider (static, hidden symbols). `src/oc_tensor.h` — the named-tensor I/O both back ends share.
- `src/oc_pack.{c,h}`, `src/oc_json.{c,h}` — the schema-2 pack reader (every `*.models.json` next
  to the binary; a capability's licence class is its own model's) and a strict JSON parser. A
  variant may list `data` files beside its one `model` file (ONNX external weights); the provider
  never opens them — the store hands a variant out only when all are verified, side by side.
- `src/oc_image.{c,h}` — resampling, normalisation, range statistics.
- `src/oc_platform.{c,h}` — mutex, sleep, clock, module directory, library loading.
- `tools/fakehost.c` (+ `tools/sha256.c`) — the fake host: drives the provider and plays the
  model store (file:// downloads, `.part` → verify → rename → `.ok` stamp last). CTest cases in
  `CMakeLists.txt`.
- `packs/dxr-open-default.models.json` — the default pack. `packs/dxr-open-sharp.models.json` — the
  research-only SHARP splat models, `local_build` (never downloaded: the user builds the blobs with
  `scripts/export_sharp.py` from the official checkpoint): `sharp-int4-1536` (one 0.58 GB file,
  `defaults.low`), `sharp-fp16-1536` (DirectML only: shape arithmetic folded in Python, all-float16 except the
  converter's default block list (Resize), fp32 I/O (checked), a 3.7 MB graph + one 1.3 GB data file,
  `defaults.medium`; no ONNX Runtime step in its recipe: ORT's saved optimised graph is not the
  same bytes on Windows and Linux) and `sharp-full-1536` (fp32: a 6 MB
  graph + one 2.6 GB external-data file the graph names by its sha256, `defaults.high`). `tests/packs/` — test packs.
- `scripts/check_model_pack.py` — pack validator (also the CI guard that no `prefetch` blob is
  non-commercial); `scripts/fetch_models.py` — dev / CI blob download with hash check;
  `scripts/rewrite_video_depth_coreml.py` — rebuilds the video-depth blobs for Core ML (scalar
  `Gather` → `Slice` + `Squeeze`), from the pack's blobs by sha256 (needs `onnx`).
- `scripts/export_sharp.py` (+ `scripts/requirements-export-sharp.txt`, pinned) — builds the SHARP
  blobs (`--variant int4|full|fp16|both`; default = what this machine's `MODEL=auto` would pick; fp16 never) from
  Apple's official checkpoint (hash-pinned, refuses any other) and writes them into the model
  store. Both outputs are byte-deterministic. The version written into a blob's metadata is its
  recipe's (`VARIANTS`), not `SCRIPT_VERSION`, so an unrelated script change never moves a pinned
  hash. Never commit or publish its output: the weights are research-only.
- `scripts/package_posix.sh` — the per-user Linux tarball; `scripts/package_deb.sh` — the system-wide
  `.deb` (built on Ubuntu 22.04; payload in `/usr/lib/displayxr/plugins/open-conversion/`, manifest
  in the plug-in root; `Depends` floor `OPENCONV_MIN_RUNTIME_VERSION` in `CMakeLists.txt`);
  `scripts/verify_deb_install_linux.sh` — its install check, root in a throwaway container only;
  `scripts/package_macos.sh` — the system-wide macOS `.pkg` (Apple silicon; payload in
  `/Library/Application Support/DisplayXR/lib/displayxr/plugins/open-conversion/`, manifest in
  `…/DisplayXR/DisplayProcessors/`; `scripts/macos/` = its preinstall (runtime floor), postinstall
  (restart a RUNNING service only) and `uninstall.sh`); `scripts/macos_sign_notarize.sh` — a
  verbatim copy of the runtime's signing script (never edit it here; re-copy it). The release
  lane signs + notarizes the `.pkg` with the org's Developer ID secrets and fails a tag it cannot
  sign.
- `cmake/OnnxRuntime.cmake`, `cmake/OpenVINO.cmake` — the pinned archives and their SHA-256.
- `tests/make_tiny_splat_model.py` — a synthetic splat model with the real I/O contract and its
  expected output (the splat CTests; needs `onnx`), plus a two-model pack (`tiny-full` stored as
  graph + external data by sha256, `tiny-int4` single-file) for the `splats-pick-*` tests.
- `include/xrt/` — vendored **verbatim** from the runtime (tag in `README.md`). Never edit.

## The contract (source of truth: the runtime repository)

- `docs/specs/runtime/conversion-provider-discovery.md` — §2 ABI + threading + hosting rules,
  §3 discovery, §4.3 readiness, §5 model packs.
- `docs/guides/vendor-plugin-onboarding.md` §9 and the conversion-provider template repo.

Rules when touching provider code:
- Read and write a top-level struct only within its `struct_size` (`SET` / `COVERS`); embedded
  structs are frozen.
- The [C] slots (`get_provider_status`, `describe_cap`, `get_generation`, `get_state`,
  `stream_get_output_desc`) answer from memory under `lock`; never load or touch I/O there.
- Blob bytes only through `host->model_resolve` / `host->model_request`. The provider never
  downloads, never writes the store, never opens a path it did not get from the host.
- Configuration only via `host->get_setting`; never `getenv`. No windows, no process-state
  changes, no network.
- Honest units: affine disparity is reported as such, with the per-frame range; never invent
  intrinsics, a scale, a near / far or a baseline.
- Version gate: ONNX Runtime missing → `ABSENT`; present but older than the compiled API →
  `FAILED(VERSION)`, never `FAILED(MODEL)`. OpenVINO missing / too old / unloadable moves the
  splat capability to the next backend (re-described), never fails it.
- Splat facts are measured, never intent: intrinsics actually unprojected through (`GIVEN` or a
  labelled `ASSUMED`), `metric = 0` unless a measured fit says otherwise, the build stamp on every
  result. The provider writes a camera block only into its own SOG output (the mono block of
  `docs/sog-camera-block.md`: the facts it measured, never a guessed baseline); a PLY carries none.
- A session never outlives the streams' temporal bindings: `release_session()` drops them first.

## Building (Windows: from a VS 2022 developer prompt)

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DOPENCONV_WERROR=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

`-DOPENCONV_TEST_MODELS_DIR=<dir>` (blobs as `<sha256>.onnx`, from `scripts/fetch_models.py`)
enables the inference tests; `-DOPENCONV_TEST_GPU=ON` adds the DirectML run.

## Conventions

- License every new file `BSL-1.0` with a `The DisplayXR Project` copyright header.
- Runtime style: tabs, 110 columns, `snake_case`, the `oc_` prefix.
- Bumping ONNX Runtime: change the version and every SHA-256 in `cmake/OnnxRuntime.cmake`
  (download each archive once and hash it), rebuild, run every test including the DirectML one.
- Changing a model: new `version` and blob; never re-point `name@version`. Re-run
  `scripts/check_model_pack.py --verify-blobs`.
- Commits: conventional-commit subjects.
