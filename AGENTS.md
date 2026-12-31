<!-- AGENTS.md · the map for a coding agent (or a person) picking this work up. Read it before you change anything. -->
# AGENTS.md

How to work on Xenithium. The full rules are in [CONTRIBUTING.md](CONTRIBUTING.md); this file is the short map, the
gates, and the task currently in flight.

## What this is

Xenithium is a C++20 / SYCL LLM inference engine for Intel discrete GPUs (Arc Pro B-series). Models live in
`src/arch/<id>/` behind `model::Arch` and `core::StepModel`, kernels in `src/kernels/`, the server in `src/server/`
and `src/serve/`. The vision encoder is a Qwen3-VL-family ViT: the tower in `src/arch/common/vision.*`, its kernels
in `src/kernels/encoder/vit*`, the image processor in `src/model/vision.cpp`.

## Before you edit: load the skills

The contribution procedure ships as **skills** — `skills/<name>/SKILL.md` — written for coding agents and read as
plain guides by people. Load every skill that matches your change **before you edit**; a reviewer checks the pull
request against them. An agent that does not discover `skills/` on its own can be given these paths.

| Your change | Skills you must use |
| --- | --- |
| A GPU kernel, or a CPU reference kernel | `skills/writing-a-kernel/SKILL.md`, `skills/checking-model-output/SKILL.md` |
| Anything on a model's token path (runtime, loader, sampler, KV cache, batch engine, tokenizer, chat template) | `skills/checking-model-output/SKILL.md` |
| A server setting (a flag, an `XEN_*` key, a default, a range, a refusal) | `skills/adding-a-setting/SKILL.md` |
| A VRAM buffer added, resized or removed | `skills/sizing-memory/SKILL.md` |
| A launch shape or constant tuned on one card | `skills/launch-profiles/SKILL.md` |
| A new model, checkpoint or weight format | `skills/adding-a-model/SKILL.md` |
| `README.md` or a page under `docs/` | `skills/documentation-maintenance/SKILL.md` |

## Build and test

The full build needs the oneAPI toolchain and Intel Arc cards. On a host without them, only the host-only code —
the `xenithium_pack` kernel library, the `HOST` arch sources, `ctest -L host` — can be compiled and run; say so in
the pull request and list the GPU gates you could not run.

```bash
scripts/install-deps.sh          # once: the oneAPI compiler, the GPU runtime, oneDNN
source scripts/oneapi-env.sh
cmake -S . -B build -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release -DCMAKE_COMPILE_WARNING_AS_ERROR=ON
scripts/build-host.sh            # incremental build into build/
ctest --test-dir build -L host --output-on-failure
scripts/test.sh                  # the host tests, then the GPU tests when no other process holds the cards
```

Warnings are errors. The GPU tests and model gates need Intel Arc Pro B-series cards.

## Conventions (the short version — full rules in CONTRIBUTING.md)

- **Opt-in and byte-equal.** A new feature is a switch, off by default. Switched off it reads nothing, books no
  VRAM, launches nothing extra and leaves every output byte-equal. A change that alters a model's output stays
  behind a switch unless the maintainers agree otherwise from its KL and speed tables.
- **Settings** are parsed in one place (the catalog, `src/settings/catalog/`) and carried in the options struct; an
  unsupported combination is refused with its reason.
- **Code:** C++20, 2-space indent, lines to about 160 columns, `snake_case` functions and files, `CamelCase` types,
  `kName` constants, a trailing `_` on members, namespaces `xenithium::<layer>`. A new file starts with
  `// Xenithium · <what>`. `std::span` / `std::string_view`, `enum class`, `std::optional`, `[[nodiscard]]`,
  designated initialisers, const-correct. Comments say why and what must stay true.
- **Tests:** every behaviour change comes with its test; a bug fix comes with a test that fails before the fix.
- **Commits:** subject `area: what changed`, where the area is an arch id or an engine part (`kernels`, `server`,
  `vision`, `launch`, `docs`, `skills`, `repo`). English only. No dead or commented-out code.
- **Pull requests:** against `dev/rc` (`master` holds releases). One topic per PR. The description has four
  sections — Problem, How it works, Measured, Gates. Commit under a name and e-mail GitHub links to your account.

## Hard constraints

- **Production is off-limits.** A production deployment of this engine runs on a separate host. Never modify its
  container, its config, or its running server, and never point a build, test or benchmark at it. Work in a branch,
  isolated from it.
- **Upstream is read-only to contributors.** Push feature branches to your fork and open the pull request from
  there against `dev/rc`.
- No Python at run time and no new third-party library without agreeing it in an issue first.

## Task in flight: CPU vision (issue #149)

> Handoff note — this section tracks work in progress on `feat/cpu-vision`. Update it as the work moves, and drop it
> (or this whole file) from a pull request that should not carry it.

**Goal.** An optional CPU vision encoder — a `--vision gpu|cpu` selector, or an `XEN_VISION_READER` setting — so a
card can give the tower's ~1 GiB of VRAM back to the hot experts / KV pool while keeping image input. Vision stays
enabled; the CPU path is an option, not a replacement. The reference behaviour: default to CPU on Intel Arc, "the
card keeps all its memory for the model."

**Branch.** `feat/cpu-vision`, based on `dev/rc`; pushed to the fork as the pull-request source.

**Done.**
- `src/kernels/encoder/vit_cpu.{hpp,cpp}` — the host bf16 GEMM `vit_linear_cpu`, mirroring `vit_linear`'s rounding
  (bf16 bits in, fp32 accumulation and post-ops, one final rounding). It is in the encoder family's `REF` list, so
  it compiles into the host-only `xenithium_pack` library the server links. A naive triple loop for now; an
  AVX2 / AVX-512 BF16 GEMM is a follow-up.
- `include/xenithium/arch/common/vision_cpu.hpp` + `src/arch/common/vision_cpu.cpp` — the host CPU tower:
  `load_vision_cpu_weights` (the checkpoint's `model.visual.*` into host RAM — bf16 as bits, the norms widened to
  fp32) and `VisionTowerCpu::encode`, the single-card pipeline of `vision.cpp` (embed, position grid, the blocks'
  norm → qkv → rope → attention → proj+residual → norm2 → fc1 → fc2+residual, the merger) over `vit_linear_cpu` and
  the `vit_ref` references, into the caller's `[tokens][out_hidden]` bf16 rows. A `HOST` source of
  `src/arch/common` (it compiles into `xenithium_model`, which links `xenithium_pack`); stateless, so several threads
  may encode at once.
- `tests/test_vision_cpu.cpp`, registered as `xenithium_test(vision-cpu LIBS xenithium_model)` — the loader on a
  synthetic shard (bit-for-bit, the norms widened), the encode's determinism, the same bits with two encodes at
  once, a changed patch, the all-zero degenerate tower, the refusals. Synthetic weights: it runs on any host, no
  card, no checkpoint. Without the toolchain it also builds by hand:
  `clang++ -std=c++20 -I include tests/test_vision_cpu.cpp src/arch/common/vision_cpu.cpp src/kernels/encoder/vit_cpu.cpp
  src/kernels/encoder/vit_ref.cpp src/kernels/pack.cpp src/model/checkpoint.cpp src/util/json.cpp -pthread`.
- `XEN_VISION_READER` (`gpu|cpu`, default `gpu`, `--vision-reader`) in the model-network catalog and the
  `Capability::cpu_vision` it needs — carried by qwen35 and qwen38 alone, the two Qwen3-VL-family archs on the shared
  `VisionStore` (muse_glimmer and nemochonk keep `C::vision` only), so `kCapabilityCount` is 30. Greyed unless
  `XEN_VISION` is on; the option's initialiser is `gpu`, so off it reads nothing and is byte-equal. `test_settings`
  covers the capability gate per arch, the needs rule, the closed list's refusal and the default.

- The backend plumbing that honours the setting (`src/serve/backend.cpp`, `include/xenithium/arch/common/
  vision_store.hpp`, `vision_cpu_store.{hpp,cpp}`, the qwen35/qwen38 model setters). A `VisionStoreView` (an abstract
  face) and a `VisionStoreHandle<Store>` (a forwarding handle) carry either store — the card's `ImageStore<VisionTower>`
  or the host's `ImageStore<VisionCpuTower>` — through `load_vision`, the model's `set_vision` and the media hook, so
  one path serves both and the GPU path stays byte-identical (the handle forwards every call; `log_vision` stays
  concrete). `load_vision` returns a `VisionStoreView`; the `cpu` branch builds the host tower and books no per-card
  tower VRAM (`vision_plan`'s `host_tower`), the `gpu` branch is unchanged but wrapped in the handle. `VisionCpuTower`
  is the `ImageTower` face over `VisionTowerCpu` — one encode at a time, monolithic (the engine thread waits for the
  whole encode; a split or a worker thread is a follow-up), the rows copied from a host staging buffer into every
  card's pool. `tests/test_vision_cpu_store.cpp` (GPU) checks the tower's parts protocol, the pool rows ==
  `VisionTowerCpu::encode` bit for bit, and the store/view end to end (add, prepare's id mapping, a second image's
  row, encode-ahead, a hit, the never-fits refusal, stats) on synthetic weights, no checkpoint. Validated on the
  grand: the full build (warnings as errors), `ctest -L host` (51/51) and the GPU `vision-cpu-store` test (29/29)
  all pass.

**Next.**
1. The tower against the goldens and the identity gate proving the GPU path is unchanged when the switch is off. Both
   need the toolchain env, the tower goldens and a checkpoint, none of which are in the repository or on the grand;
   find them or defer.
2. The pull request against `dev/rc` from the fork — four sections (Problem, How it works, Measured, Gates), listing
   the GPU gates run (the full build, `ctest -L host`, `vision-cpu-store`) and the ones deferred (goldens, identity
   gate). Drop this handoff section (or the file) from it.
3. A follow-up: split the monolithic host encode into parts, or run it on a worker thread, so the engine thread does
   not wait for a whole image — the budget is not spent in pieces today (`vision_cpu_store.hpp` documents this).

**Gotchas.**
- The GPU `vit_linear` / `vit_attention` are not bit-exact against a host loop; the gate is the whole tower against
  the fp32 goldens. The host references in `vit_ref.cpp` are the bounded truth the kernels are checked against.
- The tower goldens and the checkpoint are not in the repository; a full tower test needs them and the GPU toolchain.
