---
name: kernel-refactor-optimization
description: Guide for refactoring and optimizing Intel XPU SYCL kernels in sgl-kernel-xpu without reinventing in-tree utilities. Covers code structure (trait/Params-based op consolidation, entry validation, anonymous-namespace isolation, avoiding at::opmath_type on SYCL types), AOT .so size reduction (template-axis pruning, DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2, uniform runtime flags), and Xe2/XPU performance patterns (16B aligned_vec access, register-only SG=32 vs SLM elimination, SG=16 vs SG=32 selection, eliminating int64 division and loop modulo via multi-dim grids / FastDivmod / uint32, sycl::native::exp2 / FP32 softmax / sycl::sincos, register-cache vs L2 trade-offs). Use when refactoring, consolidating, shrinking, or optimizing kernels under src/sycl/ and include/.
---

# Kernel Refactor & Optimization (sgl-kernel-xpu)

Distilled from the XPU kernel refactoring series (`#609`, `#615`, `#634`, `#652`, `#656`, `#657`, and Norm/RoPE consolidation). Pair this with [op-coding-rules](../op-coding-rules/SKILL.md) and [stride-overflow-safety](../stride-overflow-safety/SKILL.md), which remain mandatory for every new or changed line.

## Core Principles

1. **Reuse before writing**: Every shared validation macro, dtype/vec dispatcher, aligned vector pack, device property cache, and profiler scope already exists under `src/sycl/` and `include/sgl_kernel/`. Never duplicate them per file.
2. **Validate once at the public op entry**: Check device, dtype, rank, contiguous/alignment invariants, and `c10::DeviceGuard` at the exported `at::native::xpu::*` entry. Keep internal launchers and kernels free of redundant checks.
3. **Eliminate unused AOT instantiations first**: Most binary bloat and build-time cost comes from dead template cross-products (`double`, `VEC > max_vec`, `VEC = 2`, compile-time flags that are grid-uniform).
4. **Measure every size vs. speed trade-off**: Check `readelf -p .tgtsym`, stripped/unstripped `.so` size, and `triton.testing.do_bench` across decode, L2-resident, and DRAM-resident shapes on the same device. Never guess whether a runtime flag or register cache helps or hurts.

---

## 1. Reuse Existing In-Tree Infrastructure

Before writing any helper, check and reuse these canonical facilities:

| Need | Reuse | Notes |
|---|---|---|
| Vector pack type | [aligned_vec.h](../../../include/sgl_kernel/aligned_vec.h) (`aligned_vec<T, N>`) | Shared by AOT and JIT kernels; do not define local `struct alignas(...) vec` |
| Vector width selection | [VecUtils.h](../../../src/sycl/VecUtils.h) (`kArchMaxVecBytes = 16`, `max_vec_size<T>()`, `get_vec_size(...)`) | Checks pointer alignment, outer strides, and inner dim (pass `has_tail=true` if kernel handles remainder) |
| Vector width dispatch | [Utils.h](../../../src/sycl/Utils.h) (`DISPATCH_ALIGNED_VEC_SIZE` / `DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2`) | Prunes widths `> MAX_VEC`; `NO_VEC2` skips `VEC = 2` and avoids outer-template Clang substitution bugs |
| Input / shape / dtype checks | [Utils.h](../../../src/sycl/Utils.h) (`CHECK_INPUT`, `CHECK_LAST_DIM_CONTIGUOUS_INPUT`, `CHECK_SHAPE`, `CHECK_SAME_SHAPE`, `CHECK_DTYPE`, `CHECK_DTYPES`, `CHECK_ALIGNMENT`, `CHECK_EQ`) | `CHECK_INPUT(dim, dtype, t)` supports 1, 2, or 3 arguments; `CHECK_ALIGNMENT` checks base ptr only |
| Dtype, index & bool dispatch | [Utils.h](../../../src/sycl/Utils.h) (`AT_DISPATCH_FLOATING_TYPES_V2`, `SYCL_DISPATCH_FLOATING_TYPES_V1/V2/V3`, `AT_DISPATCH_INDEX_TYPES`, `SGL_DISPATCH_BOOL*`) | Prefer `V2` (no `double`) and `AT_DISPATCH_INDEX_TYPES` (`index_t`); use `SYCL_DISPATCH_*` only when SYCL types are needed |
| FP8 / FP4 quant helpers | [QuantUtils.h](../../../src/sycl/QuantUtils.h) (`cvt_float_to_fp8_e4m3`, `castToUE8M0`, `invScaleUE8M0`), [Fp4Utils.h](../../../src/sycl/Fp4Utils.h) | Shared FP8 saturation-cast + UE8M0 + E2M1 helpers; Xe2 uses SW FP8 conversion (no hardware `fcvt`) |
| Cached XPU device queries | [Device.h](../../../src/sycl/Device.h) (`get_device_info`, `current_device_id`, `get_current_queue`, `is_bmg`, `is_xe3p`, `device_*`) | Thread-safe cached `DeviceInfo`; never call raw `getDeviceProperties` or `std::getenv` per call |
| Norm WG sizing | [Norm.h](../../../src/sycl/Norm.h) (`wide_rows_per_wave`, `max_workgroup_for_row`, `occupancy_limited_workgroup`) | Free row-WG heuristics for one-WG-per-row reductions |
| Kernel launch & SLM | [SYCLHelpers.h](../../../src/sycl/SYCLHelpers.h) (`sycl_kernel_submit`, `__SYCL_KER_CONFIG_CONVENTION__`) | Tracks events automatically when `CUTLASS_SYCL_PROFILING_ENABLED` is set |
| Profiling | [SGLKernelPerf.h](../../../src/sycl/SGLKernelPerf.h) (`SGL_PERF_SCOPE`, `SGL_KERNEL_PERF_SCOPE`, `SGL_KERNEL_PERF_BEGIN`/`END`) | `SGL_PERF_SCOPE(op, queue, bytes, flops)` compiles to `((void)0)` when profiling is off (no `#if` boilerplate) |

---

## 2. Code Structure & Style

### Module layout
1. **Consolidate related ops into one `.cpp` by operator family** (e.g., `Activation.cpp`, `RMSNorm.cpp`) when they share validation, dispatch, or kernel skeletons. Do not force unrelated fusion families (e.g., DiT multi-norm chains in `rmsnorm_scale_gate.cpp` or LayerNorm in `ScaleResidualNormScaleShift.cpp`) into the same kernel if their reduction tree or memory flow differs.
2. **Isolate internal code in an anonymous `namespace {}`**: Put kernel functors, traits, and internal launchers in `namespace {}`, exposing only `SGL_KERNEL_EXPORT` entry points in `namespace at::native::xpu`.
3. **Unify variants via `enum class OpKind` + `OpTraits<Kind>` and `Params` structs**:
   - Encode op metadata (`name`, `flops`, compile-time flags like `add_residual`, elementwise `apply()`, `kMaxVec`, `kSupportsEager`) in `OpTraits<Kind>` (and use sentinel `kHeadDim = 0` when unifying fixed-dim warp fast paths with a single dynamic CTA fallback).
   - Bundle shared kernel arguments into a trivially-copyable `*Params<scalar_t, index_t>` struct instead of repeating 15+ argument lists across Warp/CTA/Eager launchers.
   - Standardize kernel template parameter names on `scalar_t` and `index_t` (not ad-hoc `DType`/`PosT`).
4. **Never use `at::opmath_type<scalar_t>` inside `SYCL_DISPATCH_*`**:
   - PyTorch's `at::OpMathType` specializes `at::Half` and `at::BFloat16`, **not** `sycl::half` or `sycl::ext::oneapi::bfloat16` — inside `SYCL_DISPATCH_*`, `at::opmath_type<scalar_t>` silently collapses to half precision!
   - Use explicit `float` for `V2` (FP32/FP16/BF16), or `std::conditional_t<std::is_same_v<scalar_t, double>, double, float>` for `V3`.
5. **Keep macros minimal and idiomatic**:
   - Prefer templates and `if constexpr` over preprocessor macros; keep file-local macros (like `SGL_DISPATCH_HEAD_DIM` or FP8 extensions that would pull `cutlass/float8.h` into `Utils.h`) scoped locally rather than polluting `Utils.h`.
   - `AT_DISPATCH_V2` requires `NAME` to be a compile-time `constexpr` string literal (e.g. `ApplyNorm ? "op_a" : "op_b"`, not a runtime `const char*`).
6. **Preserve API/registration hygiene**:
   - Export public C++ ops in `include/sgl_kernel_ops.h` and register in `src/torch_extension_sycl.cc` under `&at::native::xpu::<op>`.
   - Use `SGL_PERF_SCOPE(op, queue, bytes, flops)` (lazy evaluation, `((void)0)` when `CUTLASS_SYCL_PROFILING_ENABLED` is off) instead of manual `#if defined(...)` blocks.

### Preconditions & boundaries
- Validate at the public entry and exit early on `numel() == 0` **after** checking shapes, dtypes, and devices so invalid empty tensors still fail fast.
- **Check SGLang CUDA/Triton parity before adding or keeping host-side guards**:
  - Do not add speculative `INT32_MAX` checks on impossible dimensions when kernel indices and grid ranges are 64-bit (`int64_t` / `size_t`, matching CUDA/Triton); only enforce 32-bit bounds when narrowing an outer index (`SO-4`).
  - Avoid unnecessary `at::assert_no_partial_overlap(output, input)` checks when matching CUDA/Triton elementwise wrappers that treat partial overlap as caller UB (`torch.empty_like(input)` or `inplace=True`), unless an explicit contract requires rejecting aliasing.
  - Whenever relaxing or omitting a legacy host check (e.g., overlap or 32-bit cap), declare the contract explicitly in a precondition comment at the C++ entry point and in the PR's *Assumptions and preconditions* section.

---

## 3. Shrinking AOT `.so` Size & Build Time

1. **Always dispatch vector width via `DISPATCH_ALIGNED_VEC_SIZE` / `DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2`**:
   - When dispatching inside an outer template function (e.g., `<kHeadDim, scalar_t>`), use `DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2(kMaxVec, vec, ...)`: Clang substitutes non-dependent `VEC_SIZE` into the callback during outer template instantiation *before* the inner generic-lambda `_max_vec` is evaluated, which triggers false `static_assert` errors with the original macro unless `if constexpr ((MAX_VEC) >= (W))` guards the macro directly.
   - For multi-operand mixed-dtype kernels, cap `MAX_VEC` by the widest element type (`std::min(max_vec_size<input_t>(), max_vec_size<weight_t>())`): this prevents both dead `VEC=8` instantiations and illegal 32B loads (`aligned_vec<float, 8>`).
2. **Prune rarely hit vector widths (`VEC = 2`)**:
   - Standardize on `{1, 4, 8}` for 2-byte types and `{1, 4}` for 4-byte types via `DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2` (clamps `2 -> 1` and drops the `2` case cleanly).
3. **Check real callers before pruning dtypes or runtime-switching**:
   - Verify actual caller dtypes (e.g., SGLang passes both `int32` and `int64` `positions` and both `float32` and `bfloat16` caches); keep `AT_DISPATCH_INDEX_TYPES` (`index_t`) where both occur instead of `void* + bool` branches inside inner loops.
   - For runtime cache dtypes (`float32` vs `scalar_t`/`bf16`), hoist `if (cache_is_fp32)` **outside** `#pragma unroll` loops to a templated `apply_rope<CacheT>(...)` helper: avoids doubling kernel instantiations while eliminating per-element `switch` regressions (-10% to -14% measured if kept inside loops).
   - **Never blindly move `OpKind` to runtime**: For compute-heavy/transcendental variants (e.g., `gelu_tanh`, `gelu`, `silu`), a runtime `switch` bloats live registers/instructions (-6% to -8%). Only collapse flags when benchmarks confirm parity.
4. **Collapse redundant boolean/mode axes**:
   - Encode uncached fallback as `ITERS == 0` instead of adding a separate `bool CacheInputs` template parameter.
   - Drop `double` (`FP64`) dispatch where CUDA does not support it (`AT_DISPATCH_FLOATING_TYPES_V2` instead of `AT_DISPATCH_FLOATING_TYPES_AND2`).
   - Bound register-cached `ITERS` buckets to what actually helps (e.g., `{1, 4, 0}` vs `{1..8, uncached}`).
   - Keep CTA fallbacks outside `VEC_SIZE` and `kHeadDim` template axes when scalar runtime-dim staging is only a rare corner case.

---

## 4. XPU / Xe2 Performance Optimization Tips

1. **Respect the 16-byte (`kArchMaxVecBytes = 16`) vector width**:
   - On Xe2 (BMG), 128-bit (16B) vector loads/stores (`aligned_vec<bf16/half, 8>` or `aligned_vec<float, 4>`) match LSC hardware transactions. 32B loads/stores degrade throughput (e.g. `ScaleResidualNormScaleShift` FP32 improved **1.35x–1.67x** moving from `vec=8` to `vec=4`).
   - Always dereference `reinterpret_cast<const Vec*>(ptr)[i]` / `*reinterpret_cast<const Vec*>(ptr)` rather than calling `sycl::vec::load/store` member helpers, which can scalarize under IGC.
   - For interleaved pair kernels (e.g., `[gate, up]` in `SwigluInterleavedKernel`), prefer **two 16B `Vec` loads** (`in_vec[2*i]`, `in_vec[2*i + 1]`) over one 32B `aligned_vec<T, 2*N>` load: it keeps memory accesses at 16B, reuses `get_vec_size(..., /*has_tail=*/true)`, and lets 16B/8B-aligned slices vectorize instead of falling back to scalar (+29% to +53% on BF16 slices).
2. **Eliminate device integer division (`int64_t` and inner-loop `%`)**:
   - Intel Xe GPUs have no native integer divide instruction: compile-time constant divisors fold to shifts/magic multiplies, runtime `uint32_t`/`int32_t` div lowers to ~15–30 instructions (`math.inv` approx), and **`int64_t` div/mod** expands to long software sequences that inflate GRF usage (caused **-10% to -31%** regressions in `Rope.cpp`, and **+5%–7.6%** gain in `FusedQIndexerRopeHadamardQuant` when narrowed to `uint32_t`).
   - **Priority ladder for runtime `/` and `%`**:
     1. **2D/3D `nd_item<2>` / `nd_item<3>`**: Prefer when splitting a 1D index into logical grid dims with trivial per-dim mapping or inside heavy loops (`RotaryEmbedding_3D`, `MRoPEKernel`).
     2. **`constexpr` / template**: Use when the divisor takes a small fixed set of values (`group_size`, `sub_group_size`, `VEC_SIZE`).
     3. **Host-precomputed `cutlass::FastDivmod`**: Use for runtime divisors in hot loops or persistent tile schedulers that cannot map to `nd_range` (e.g., `mla_tile_scheduler.hpp`, `xe_tile_scheduler.hpp`).
     4. **Incremental counter**: Replace `i / N` and `i % N` across contiguous loop iterations with carry-over `(row, col)` counters. **Never put runtime `%` inside `#pragma unroll` loops**: e.g., `(dim * 2) % rope_dim` in NeoX RoPE halved bandwidth; replace with `half_base = lane * elems - (first_half ? 0 : rope_dim / 2)` + `half_base + i` (**1.62x** speedup on `fused_inplace_qknorm_rope`).
     5. **Bounded `uint32_t` on cold paths (stop here)**: On memory-bound one-shot kernels (`~400 GB/s`), a single `uint32_t` `/` & `%` per sub-group costs only `0%–3.7%` vs `nd_item<2>`, while `nd_item<1>` avoids idle-lane waste for small/odd `num_heads` (`1..7`). Always guard the narrowing with a host `TORCH_CHECK(... <= UINT32_MAX)` (`SO-4`), and widen back to `int64_t` before any stride multiply or global pointer offset (`static_cast<int64_t>(idx) * stride`).
3. **Eliminate SLM + WG barriers whenever a row fits in one `SG=32` sub-group**:
   - Staging `<= 512` elements per row in SLM + `item.barrier(local_space)` caps occupancy and bottlenecks bandwidth on Xe2. Replacing SLM CTA paths with register-only `SG=32` (`16` elems/lane at `hd=512`, `4` elems/lane at `hd=128`) + sub-group XOR shuffles + 16B coalesced stores achieved massive gains:
     - `fused_q_norm_rope (hd=512)`: `162.5 -> 256.7 GB/s` (**1.58x**)
     - `FusedNormRopeFlashMLAKernel (hd=512)` (4-lane XOR reduction for 64-elem UE8M0 scales): **2.29x–5.20x** (`bs=4096` FP8 `212.7 -> 40.9 us`)
     - `FusedNormRopeIndexerKernel (hd=128)` (128-pt FWHT via 5 sub-group XOR butterflies, 0 SLM vs 3 SLM arrays + 8 barriers): **2.83x–3.75x** (`212 -> 56.6–74.6 us`).
   - Also drop redundant `sycl::group_barrier(sg)` around `sycl::permute_group_by_xor` (sub-group shuffles are implicitly synchronized).
4. **Pick `sub_group_size` (`16` vs `32`) and in-place register flow by bottleneck**:
   - **`SG=16`** wins on BF16/FP16 memory-bound `hd <= 128` (`8` elems/lane → 16B `VecSize=8`) and handles `hd=96` (`96/16=6` even).
   - **`SG=32`** wins when compute, register pressure, or software FP8 conversions dominate (`cutlass::float_e4m3_t`, `hd=256`, `hd=512`): halves per-lane work/conversions and improved `fused_qk_rope` / `fused_qk_norm_rope` FP8 & `hd=256` by **1.30x–2.22x**.
   - **Rotate in-place**: Do not allocate extra full-row arrays (`elements2[]`, `cos_vals[]`, `sin_vals[]`); rotating `elements[]` in-place cut GRF pressure and boosted `fused_qk_norm_rope (hd=256)` **+1.59x**.
5. **Use SYCL single-precision math built-ins, `native::exp2`, and `sycl::sincos`**:
   - Always write `sycl::exp`, `sycl::exp2`, `sycl::erf`, `sycl::tanh`, `sycl::rsqrt` (avoid `::erf` / `std::pow`, which can fall back to slow double/polynomial paths).
   - **Hardware Extended Math (EM) unit & Softmax (`exp` / `exp2` in FP32)**:
     - Intel Xe's EM unit executes `math.exp` natively as **`2^x` (`exp2`)**, not `e^x`. `sycl::native::exp2(x)` maps to a single hardware `math.exp` (~2–3 ULP); `sycl::native::exp(x)` adds `x * log2(e)`; full `sycl::exp(x)` adds extra precision/edge-case overhead. In softmax / attention hot loops (e.g., `xe_fmha_fwd_mainloop.hpp`), fold `log2(e)` into the precomputed scale (`sm_scale * log2(e)`) and call `sycl::native::exp2` directly.
     - **Always promote `bf16`/`fp16` to `fp32` for `exp` and softmax**: Xe EM has no native `bf16` `math.exp` (`bf16 -> fp32` is nearly free), `bf16`'s 7-bit mantissa loses accuracy in `exp` + `sum` reductions, and `fp16` overflows easily. Compute `max`, `native::exp(2)`, `sum`, and `1.0f / sum` in `fp32`, and cast back only on final store (`OP-7`).
   - Note precision and downstream effects: switching `::erf` (FP64 emulation) to FP32 `sycl::erf` narrows intermediate precision to float (matching CUDA FlashInfer, safe for FP16/BF16 outputs—state it in the PR); switching `expf` to `sycl::exp` in activation ops can flip ~0.2% of downstream UE8M0 power-of-2 boundaries against fused quant kernels that use a different formula/rounding (e.g. `sycl::tanh` + intermediate BF16 cast in `per_token_group_quant_8bit_v2.cpp`).
   - Use **`sycl::sincos(theta, &c)`** instead of separate `sycl::sin(theta)` + `sycl::cos(theta)` when full IEEE accuracy is needed (**1.75x** faster on `FusedQKNormRopeKernel` with identical accuracy); use `sycl::native::sin/cos` only where reduced precision is acceptable.
   - Note: Xe2 (`SYCL_INTEL_TARGET == 20`) has no hardware FP8 `fcvt`; only Xe35 (`>= 35`) supports `cute::Xe_Quantize_Optimized`.
6. **Watch register pressure vs. L2 cache residency (`CacheInputs` / `ITERS`)**:
   - Caching full rows in thread registers (`vec_t reg[ITERS]`) saves a second DRAM read on decode and very large batches (`4096x2048`), but large `ITERS` (e.g. `ITERS = 8`, 128B/lane = ~32 GRFs) combined with small work-groups (`wg = 64`) can hurt by 7%–19% on L2-resident batches (`512/1024 x 4096/8192`) compared to a 2-pass `wg = 256` kernel that reloads from L1/L2.
   - Cap `kMaxNormCachedIters = 4` (`{1, 4, 0}`) or tune WG occupancy so register arrays never spill or starve EU threads.
7. **Fill the GPU on decode (small `num_tokens`, large `dim`) without regressing tiny latency-bound shapes**:
   - One-WG-per-row leaves `(gpu_subslice_count - num_tokens)` Xe-cores idle when `num_tokens` is small.
   - For pure elementwise ops (`ActivationAndMulKernel`), split long rows across multiple WGs along `range<2>(num_tokens, row_groups * wg_size)` when `num_tokens < 2 * gpu_subslice_count` and `bound > kMinVecsPerSplitWg`. Note that changing `>` to `>=` is a no-op if `bound / kMinVecsPerSplitWg == 1`, while shrinking `kMinVecsPerSplitWg` too far (e.g. `32`) hurts `1x14336`; also expect ~0.3 us multi-WG dispatch overhead on ~4–5 us small-batch shapes (`num_tokens ~ 16 < target_wgs`).
   - Balance `vec_size` narrowing between bandwidth-bound batches and latency-bound decode: keep wide `vec_size = 8` on large-batch `dim = 1024..4096` (do not shrink just because `dim / vec_size < 1024`), **but** shrink `vec_size` on tiny latency-bound launches (`num_tokens * (dim / vec_size) < target_wgs * 32` and `(dim / next_vec) <= max_wg`) so more active lanes hide heavy transcendental latency (`8x` unrolled `sycl::tanh` in `gelu_tanh` regressed `1x1024` to `0.63x` until `vec_size` shrank to `1`).
8. **Exact reduction-order matching & Clang `fp contract(off)` scope**:
   - When a fused kernel replaces a PyTorch eager BF16 chain bit-for-bit (e.g., `rmsnorm_scale_gate.cpp`, `fused_inplace_qknorm_rope(round_norm_before_rope=True)`), document the exact `torch-xpu` reduction tree (`kExactLanes`, chunk size, rounding points) and guard behind explicit preconditions.
   - **`#pragma clang fp contract(off)` is function-scoped**: when extracting a helper (e.g., `apply_eager_rope`) out of `operator()`, repeat `#pragma clang fp contract(off)` inside the helper itself or FMA contraction will re-enable on FP32 cache paths and break bit-exact parity.

---

## 5. Verification Checklist for Refactor & Optimization PRs

1. **Static & rule gates**:
   - `python3 .claude/skills/op-coding-rules/scan_op_rules.py --diff main` → 0 unexpected hits.
   - `python3 .claude/skills/stride-overflow-safety/scan_stride_overflow.py --diff main` → 0 hits.
   - `pre-commit run --files $(git diff --name-only main...HEAD)` → clean.
2. **Binary & kernel footprint (compare against `main` on the same build flags)**:
   - Record unstripped (`build/src/libsgl-ops-sycl-*.so`) and stripped (wheel `_xe20/*.so` or `strip`) byte sizes together with the exact toolchain and flags (`torch` version, `icpx` version, `USE_SYCL_JIT`, `DPCPP_SYCL_TARGET`), since different `torch`/`icpx` versions shift `.so` sizes by ~1–2%.
   - Record `readelf -p .tgtsym <so> | grep -cE '^\s*\['` to confirm dead kernel instantiations were actually pruned.
3. **Correctness, alignment & downstream checks**:
   - Run all affected pytest suites (`pytest -q tests/test_*.py`), including `0`-element tensors, odd tails, and **every** `vec_size` alignment tier (`32B/16B`, `8B` `kMaxVec/2`, and unaligned `N=1` scalar).
   - If modifying activation math built-ins, also run downstream fused-vs-unfused quantization checks (e.g., `bench_per_token_group_quant_8bit_v2.py` `calculate_diff`) to catch UE8M0 scale boundary shifts early.
   - Derive every new tolerance from output dtype ULP + intermediate math error, and verify sensitivity against an injected bug.
4. **Benchmark sweep (same device & driver, before vs. after `main`)**:
   - Cover decode (`batch = 1..20`), L2-resident medium batches (`128..1024`), and DRAM-resident large shapes (`4096..16384`), plus unaligned view slices if vector alignment logic changed.
   - Watch out for benchmark bugs when refactoring (e.g., `.clone()` inside the timed lambda, wrong 1D weight byte counts, L2-resident runs masquerading as DRAM bandwidth, or concurrent `pytest`/GPU processes distorting timings), and cross-check summary metrics for arithmetic consistency (e.g. mean latency change vs mean bandwidth change).
   - **Environment note**: Build with `source /opt/intel/oneapi/setvars.sh` + `USE_SYCL_JIT=ON`, then run `pytest` and benchmarks either in a clean shell without `setvars.sh` (for pure AOT tests) or, when a benchmark compiles JIT kernels at runtime (`bench_jit_*.py` needing `icpx` in `PATH`), source `setvars.sh` and prepend `$CONDA_PREFIX/lib` to `LD_LIBRARY_PATH` so conda's `libur_loader`/`libsycl` avoids `urGraphGetIdExp` symbol collisions.
5. **PR description & placeholder sync before requesting review**:
   - Verify `gh pr view <num> --json body -q .body` contains **zero** `<!-- AUTHOR: ... -->` placeholders before marking ready or requesting review; never reply `"Filled in ..."` on a thread without updating the actual PR body (if `gh pr edit --body-file` hits classic Projects deprecation errors, update via `gh api -X PATCH repos/<owner>/<repo>/pulls/<num> --input -` and re-read to verify).
   - After every follow-up commit, re-sync `git diff --numstat`, test counts, tolerance formulas / max observed errors, `.so` sizes, and benchmark tables in the PR body to the exact HEAD commit, and explicitly note any side cleanups or tolerance changes in touched `benchmark/` or `tests/` files.
