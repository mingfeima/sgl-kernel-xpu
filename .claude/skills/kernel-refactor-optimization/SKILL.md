---
name: kernel-refactor-optimization
description: Guide for refactoring and optimizing Intel XPU SYCL kernels in sgl-kernel-xpu without reinventing in-tree utilities. Covers code structure (trait-based op consolidation, entry validation, anonymous-namespace isolation), AOT .so size reduction (template-axis pruning, DISPATCH_ALIGNED_VEC_SIZE, uniform runtime flags), and Xe2/XPU performance patterns (16B vector access, zero-division 3D grids, register-cache vs L2 trade-offs, SYCL built-in math, decode multi-WG splitting). Use when refactoring, consolidating, shrinking, or optimizing kernels under src/sycl/ and include/.
---

# Kernel Refactor & Optimization (sgl-kernel-xpu)

Distilled from the XPU kernel refactoring series (`#609`, `#615`, `#634`, `#652`, `#656`, `#657`). Pair this with [op-coding-rules](../op-coding-rules/SKILL.md) and [stride-overflow-safety](../stride-overflow-safety/SKILL.md), which remain mandatory for every new or changed line.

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
| Vector width dispatch | [Utils.h](../../../src/sycl/Utils.h) (`DISPATCH_ALIGNED_VEC_SIZE(MAX_VEC, VEC, ...)`) | Prunes widths `> MAX_VEC` at compile time via generic-lambda `if constexpr` (`[stmt.if]/2`) |
| Input / shape / dtype checks | [Utils.h](../../../src/sycl/Utils.h) (`CHECK_INPUT`, `CHECK_LAST_DIM_CONTIGUOUS_INPUT`, `CHECK_SHAPE`, `CHECK_SAME_SHAPE`, `CHECK_DTYPE`, `CHECK_DTYPES`, `CHECK_ALIGNMENT`, `CHECK_EQ`) | `CHECK_INPUT(dim, dtype, t)` supports 1, 2, or 3 arguments; `CHECK_ALIGNMENT` checks base ptr only |
| Dtype & bool dispatch | [Utils.h](../../../src/sycl/Utils.h) (`AT_DISPATCH_FLOATING_TYPES_V2`, `SYCL_DISPATCH_FLOATING_TYPES_V1/V2/V3`, `AT_DISPATCH_WEIGHT_TYPES`, `SGL_DISPATCH_BOOL*`) | Prefer `AT_DISPATCH_FLOATING_TYPES_V2` / `SYCL_DISPATCH_*_V2` (FP32/FP16/BF16, no `double`); use `SYCL_DISPATCH_*` only when SYCL types are needed |
| Cached XPU device queries | [Device.h](../../../src/sycl/Device.h) (`get_device_info`, `current_device_id`, `get_current_queue`, `is_bmg`, `is_xe3p`, `device_*`) | Thread-safe cached `DeviceInfo`; never call raw `getDeviceProperties` or `std::getenv` per call |
| Norm WG sizing | [Norm.h](../../../src/sycl/Norm.h) (`wide_rows_per_wave`, `max_workgroup_for_row`, `NormConfig::occupancy_limited_workgroup`) | Shared row-WG heuristics for one-WG-per-row reductions |
| Kernel launch & SLM | [SYCLHelpers.h](../../../src/sycl/SYCLHelpers.h) (`sycl_kernel_submit`, `__SYCL_KER_CONFIG_CONVENTION__`) | Tracks events automatically when `CUTLASS_SYCL_PROFILING_ENABLED` is set |
| Profiling | [SGLKernelPerf.h](../../../src/sycl/SGLKernelPerf.h) (`SGL_KERNEL_PERF_SCOPE`, `SGL_KERNEL_PERF_BEGIN`/`END`) | Zero-cost when profiling is off; never write manual `GPU_Clock` + `queue.wait()` |

---

## 2. Code Structure & Style

### Module layout
1. **Consolidate related ops into one `.cpp` by operator family** (e.g., `Activation.cpp`, `RMSNorm.cpp`) when they share validation, dispatch, or kernel skeletons. Do not force unrelated fusion families (e.g., DiT multi-norm chains in `rmsnorm_scale_gate.cpp` or LayerNorm in `ScaleResidualNormScaleShift.cpp`) into the same kernel if their reduction tree or memory flow differs.
2. **Isolate internal code in an anonymous `namespace {}`**: Put kernel functors, traits, and internal launchers in `namespace {}`, exposing only `SGL_KERNEL_EXPORT` entry points in `namespace at::native::xpu`.
3. **Unify variants via `enum class OpKind` + `OpTraits<Kind>`**:
   - Encode op metadata (`name`, `flops`, compile-time flags like `add_residual`, elementwise `apply()`) in `OpTraits<Kind>`.
   - Share one `launch_<family><Kind>(...)` entry template and one kernel template across the family (`ActivationAndMulKernel`, `RMSNormKernel`).
4. **Keep macros minimal and idiomatic**:
   - Prefer templates and `if constexpr` over preprocessor macros.
   - When a small file-local macro is genuinely cleaner (e.g., `SGL_ACT_PERF_SCOPE` or `DISPATCH_*`), define `#undef` right after use and do not wrap standard C++20 helpers or local variable names unnecessarily.
5. **Preserve API/registration hygiene**:
   - Export public C++ ops in `include/sgl_kernel_ops.h` and register in `src/torch_extension_sycl.cc` under `&at::native::xpu::<op>`.
   - Keep `SGL_KERNEL_PERF_SCOPE` wrapped under `#if defined(CUTLASS_SYCL_PROFILING_ENABLED)` (or a zero-cost no-op macro) so non-profiling builds pay zero host arithmetic.

### Preconditions & boundaries
- Validate at the public entry and exit early on `numel() == 0` **after** checking shapes, dtypes, and devices so invalid empty tensors still fail fast.
- Do not add speculative `INT32_MAX` checks on impossible dimensions unless narrowing an outer index to 32-bit; prefer carrying `int64_t` strides and indices end-to-end (`SO-1`..`SO-3`).
- Avoid unnecessary `at::assert_no_partial_overlap(output, input)` checks when matching CUDA/Triton elementwise wrappers that write to `torch.empty_like(input)` or explicit `inplace=True` (unless an explicit test/contract requires rejecting aliasing).

---

## 3. Shrinking AOT `.so` Size & Build Time

1. **Always dispatch vector width via `DISPATCH_ALIGNED_VEC_SIZE(MAX_VEC, vec, ...)`**:
   - `MAX_VEC` must be a compile-time constant expression passed through the macro's generic-lambda `std::integral_constant` wrapper so discarded `if constexpr` branches (`VEC > MAX_VEC`) never instantiate unreachable SYCL device kernels.
   - For multi-operand mixed-dtype kernels, cap `MAX_VEC` by the widest element type (`std::min(max_vec_size<input_t>(), max_vec_size<weight_t>())`): this prevents both dead `VEC=8` instantiations and illegal 32B loads (`aligned_vec<float, 8>`).
2. **Prune rarely hit vector widths (`VEC = 2`)**:
   - Standardize on `{1, 4, 8}` for 2-byte types and `{1, 4}` for 4-byte types by clamping `if (vec_size == 2) vec_size = 1;` on the host and adding an `if constexpr (VEC_SIZE == 2) { TORCH_INTERNAL_ASSERT(false, ...); }` guard inside `DISPATCH_ALIGNED_VEC_SIZE`.
   - Note: subset-pruning `if constexpr` branches inside `DISPATCH_ALIGNED_VEC_SIZE` must always have an `else { TORCH_INTERNAL_ASSERT(false, ...); }` so unsupported widths fail loudly instead of silently no-oping.
3. **Collapse compile-time flags when grid-uniform and branchless**:
   - `weight_offset` (`0.0f` vs `1.0f` for RMSNorm vs GemmaRMSNorm) or `round_sigmoid` (`bool` in `SigmoidMulKernel`): uniform across every work-item in the launch, so passing as a kernel struct field halves AOT `.tgtsym` count with zero warp/sub-group divergence.
   - **Caution**: When `round_sigmoid` runs inside fast-math FP32, explicitly emit `x * static_cast<sycl::half>(s)` on `sycl::half` so the compiler does not fold away `static_cast<float>(static_cast<half>(s))`.
   - **Never blindly move `OpKind` to runtime**: For compute-heavy/transcendental variants (e.g., `gelu_tanh`, `gelu`, `silu` in `ActivationAndMulKernel`), a runtime `switch` can bloat live registers/instructions and regress throughput (measured -6% to -8% on `gelu_tanh`). Only collapse flags when benchmarks confirm parity.
4. **Collapse redundant boolean/mode axes**:
   - Encode uncached fallback as `ITERS == 0` instead of adding a separate `bool CacheInputs` template parameter.
   - Drop `double` (`FP64`) dispatch where CUDA does not support it (`AT_DISPATCH_FLOATING_TYPES_V2` instead of `AT_DISPATCH_FLOATING_TYPES_AND2`).
   - Bound register-cached `ITERS` buckets to what actually helps (e.g., `{1, 4, 0}` vs `{1..8, uncached}`).

---

## 4. XPU / Xe2 Performance Optimization Tips

1. **Respect the 16-byte (`kArchMaxVecBytes = 16`) vector width**:
   - On Xe2 (BMG), 128-bit (16B) vector loads/stores (`aligned_vec<bf16/half, 8>` or `aligned_vec<float, 4>`) match LSC hardware transactions. 32B loads/stores degrade throughput (e.g. `ScaleResidualNormScaleShift` FP32 improved **1.35x–1.67x** moving from `vec=8` to `vec=4`).
   - Always dereference `reinterpret_cast<const Vec*>(ptr)[i]` / `*reinterpret_cast<const Vec*>(ptr)` rather than calling `sycl::vec::load/store` member helpers, which can scalarize under IGC.
   - For interleaved pair kernels (e.g., `[gate, up]` in `SwigluInterleavedKernel`), prefer **two 16B `Vec` loads** (`in_vec[2*i]`, `in_vec[2*i + 1]`) over one 32B `aligned_vec<T, 2*N>` load: it keeps memory accesses at 16B, reuses `get_vec_size(..., /*has_tail=*/true)`, and lets 16B/8B-aligned slices vectorize instead of falling back to scalar (+29% to +53% on BF16 slices).
2. **Eliminate device integer division**:
   - Intel Xe GPUs have no native integer divide instruction; per-element `idx / dim` or `col / head_dim` compiles to expensive software sequences.
   - **Host-side 3D grid mapping (`nd_range<3>`)**: Map `(d0, d1, d2)` (or `(row, head, col_in_head)`) directly onto hardware work-group IDs (`item.get_group(0/1/2)`) with precomputed `int64_t` strides, and fold contiguous leading dimensions to `(rows, 1, 1)` on the host.
   - For narrow inner dimensions (`vecs_per_head < sub_group_size`, e.g., `head_dim = 12`), pack multiple heads into one work-group (`local_range = {1, heads_in_wg, vecs_per_head}`) so sub-group lanes stay utilized.
3. **Use SYCL single-precision math built-ins**:
   - Always write `sycl::exp`, `sycl::erf`, `sycl::tanh`, `sycl::rsqrt` (or `sycl::native::exp` / `sycl::native::recip` where ~1e-6 relative FP32 precision is acceptable for BF16/FP16).
   - **Never call `::erf(...)` or `std::erf(...)` without checking precision**: `::erf(float)` can silently route through double-precision emulation on device (`gelu_and_mul` sped up **2.2x–7.7x** just by switching `::erf` to `sycl::erf`).
4. **Watch register pressure vs. L2 cache residency (`CacheInputs` / `ITERS`)**:
   - Caching full rows in thread registers (`vec_t reg[ITERS]`) saves a second DRAM read on decode and very large batches (`4096x2048`), but large `ITERS` (e.g. `ITERS = 8`, 128B/lane = ~32 GRFs) combined with small work-groups (`wg = 64`) can hurt by 7%–19% on L2-resident batches (`512/1024 x 4096/8192`) compared to a 2-pass `wg = 256` kernel that reloads from L1/L2.
   - Cap `kMaxNormCachedIters = 4` (`{1, 4, 0}`) or tune WG occupancy so register arrays never spill or starve EU threads.
5. **Fill the GPU on decode (small `num_tokens`, large `dim`)**:
   - One-WG-per-row leaves `(gpu_subslice_count - num_tokens)` Xe-cores idle when `num_tokens` is small.
   - For pure elementwise ops (`ActivationAndMulKernel`), split long rows across multiple WGs along `range<2>(num_tokens, row_groups * wg_size)` when `num_tokens < 2 * gpu_subslice_count` and `bound > kMinVecsPerSplitWg`.
   - Fix `vec_size` narrowing guards so wide rows (`dim = 1024..4096`) do not prematurely shrink `vec_size` just to saturate `wg_size = 1024` (e.g., only shrink `vec_size` if `dim / vec_size < 32`).
6. **Exact reduction-order matching (when eager parity is required)**:
   - When a fused kernel replaces a PyTorch eager BF16 chain bit-for-bit (e.g., `rmsnorm_scale_gate.cpp`, `rmsnorm_indexed_scale_shift.cpp`), document the exact `torch-xpu` reduction tree (`kExactLanes`, chunk size, rounding points) and guard the exact-order fast path behind explicit shape/alignment preconditions, keeping a generic fallback for all other valid shapes.

---

## 5. Verification Checklist for Refactor & Optimization PRs

1. **Static & rule gates**:
   - `python3 .claude/skills/op-coding-rules/scan_op_rules.py --diff main` → 0 unexpected hits.
   - `python3 .claude/skills/stride-overflow-safety/scan_stride_overflow.py --diff main` → 0 hits.
   - `pre-commit run --files $(git diff --name-only main...HEAD)` → clean.
2. **Binary & kernel footprint (compare against `main` on the same build flags)**:
   - Record unstripped (`build/src/libsgl-ops-sycl-*.so`) and stripped (wheel `_xe20/*.so`) byte sizes.
   - Record `readelf -p .tgtsym <so> | grep -cE '^\s*\['` to confirm dead kernel instantiations were actually pruned.
3. **Correctness & alignment coverage**:
   - Run all affected pytest suites (`pytest -q tests/test_*.py`), including `0`-element tensors, odd tails, and **every** `vec_size` alignment tier (`32B/16B`, `8B` `kMaxVec/2`, and unaligned `N=1` scalar).
   - Derive every new tolerance from output dtype ULP + intermediate math error, and verify sensitivity against an injected bug.
4. **Benchmark sweep (same device & driver, before vs. after `main`)**:
   - Cover decode (`batch = 1..20`), L2-resident medium batches (`128..1024`), and DRAM-resident large shapes (`4096..16384`), plus unaligned view slices if vector alignment logic changed.
   - Watch out for benchmark bugs when refactoring (e.g., `.clone()` inside the timed lambda, wrong 1D weight byte counts, L2-resident runs masquerading as DRAM bandwidth).
