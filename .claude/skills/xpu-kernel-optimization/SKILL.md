---
name: xpu-kernel-optimization
description: Guide for refactoring and optimizing Intel XPU SYCL kernels in sgl-kernel-xpu without reinventing in-tree utilities. Covers code structure (trait/Params-based op consolidation, struct partial specialization, profiling macros, entry validation, anonymous-namespace isolation, avoiding at::opmath_type on SYCL types), AOT .so size reduction (template-axis pruning, DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2, uniform runtime flags), Xe2/XPU performance patterns (16B aligned_vec with mandatory A/B verification, branchless FP8/UE8M0 bit-ops, aggregate L2 working-set sizing, register-only SG=32 vs SLM elimination and proper SLM tuning, eliminating int64 division), and Xe3P (CRI SKU4/SKU1) tuning. Use when refactoring, consolidating, shrinking, or optimizing Intel XPU kernels under src/sycl/ and include/.
---

# XPU Kernel Refactor & Optimization (sgl-kernel-xpu)

Distilled from the XPU kernel refactoring series (`#609`, `#615`, `#634`, `#652`, `#656`, `#657`, and Norm/RoPE consolidation). Pair this with [op-coding-rules](../op-coding-rules/SKILL.md) and [stride-overflow-safety](../stride-overflow-safety/SKILL.md), which remain mandatory for every new or changed line. For deep-dive Intel Xe SLM architecture trade-offs and tuning rules, see [references/slm-optimization.md](references/slm-optimization.md).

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
| Vector pack type | [aligned_vec.h](../../../include/sgl_kernel/aligned_vec.h) (`aligned_vec<T, N>`, `load`/`store`/`zero`/`fill`/`cast`/`cast_from`/`fma`/`apply`, `load_aligned`, `store_aligned`) | Shared by AOT and JIT kernels; prefer `aligned_vec` SIMD expressions (`fma`, `cast<float>()`, `apply(Functor{})` — pass functor structs, never free-function pointers in SYCL) over manual lane loops. Extend `aligned_vec<T, N>` on demand with strongly-typed generic ops modeled on FlashInfer/CUTLASS, keeping the header zero-dependency |
| Vector width selection | [VecUtils.h](../../../src/sycl/VecUtils.h) (`kArchMaxVecBytes = 16`, `max_vec_size<T>()`, `get_vec_size(...)`) | Checks pointer alignment, outer strides, and inner dim (pass `has_tail=true` if kernel handles remainder) |
| Vector width dispatch | [Utils.h](../../../src/sycl/Utils.h) (`DISPATCH_ALIGNED_VEC_SIZE` / `DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2`) | Prunes widths `> MAX_VEC`; `NO_VEC2` skips `VEC = 2` and avoids outer-template Clang substitution bugs |
| Input / shape / dtype checks | [Utils.h](../../../src/sycl/Utils.h) (`CHECK_INPUT`, `CHECK_LAST_DIM_CONTIGUOUS_INPUT`, `CHECK_SHAPE`, `CHECK_SAME_SHAPE`, `CHECK_DTYPE`, `CHECK_DTYPES`, `is_ptr_aligned`, `CHECK_ALIGNMENT`, `CHECK_EQ`, `div_up`, `divmod_idx`) | `CHECK_INPUT(dim, dtype, t)` supports 1, 2, or 3 arguments; `CHECK_ALIGNMENT` checks base ptr only; keep op-specific math helpers (e.g., `fast_sigmoid`/`fast_silu` in `causal_conv1d.h`) in their op header rather than `Utils.h` |
| Dtype, index & bool dispatch | [Utils.h](../../../src/sycl/Utils.h) (`AT_DISPATCH_FLOATING_TYPES_V2`, `SYCL_DISPATCH_FLOATING_TYPES_V1/V2/V3`, `AT_DISPATCH_INDEX_TYPES`, `SGL_DISPATCH_BOOL*`) | Prefer `V2` (no `double`) and `AT_DISPATCH_INDEX_TYPES` (`index_t`); use `SYCL_DISPATCH_*` only when SYCL types are needed |
| FP8 / FP4 quant helpers | [QuantUtils.h](../../../src/sycl/QuantUtils.h) (`cvt_float_to_fp8_e4m3`, `castToUE8M0`, `invScaleUE8M0`), [Fp4Utils.h](../../../src/sycl/Fp4Utils.h) | Shared FP8 saturation-cast + UE8M0 + E2M1 helpers; Xe2 uses SW FP8 conversion (no hardware `fcvt`) |
| Cached XPU device queries | [Device.h](../../../src/sycl/Device.h) (`get_device_info`, `current_device_id`, `get_current_queue`, `is_bmg`, `is_xe3p`, `device_*`) | Thread-safe cached `DeviceInfo`; never call raw `getDeviceProperties` or `std::getenv` per call |
| Norm WG sizing | [Norm.h](../../../src/sycl/Norm.h) (`wide_rows_per_wave`, `max_workgroup_for_row`, `occupancy_limited_workgroup`) | Free row-WG heuristics for one-WG-per-row reductions |
| Sub-group XOR butterfly | [SubGroupReduce.h](../../../src/sycl/SubGroupReduce.h) (`subgroup_reduce_xor`, `subgroup_reduce_xor_strided`, `MaxOp`, `SumOp`, `Top2Op`, `ArgMaxOp`, `WeightedArgMaxOp`) | Compile-time constant XOR masks (`16/8/4/2/1`) so IGC emits single-instruction hardware swizzles |
| Kernel launch & SLM | [SYCLHelpers.h](../../../src/sycl/SYCLHelpers.h) (`sycl_kernel_submit`, `__SYCL_KER_CONFIG_CONVENTION__`) | Tracks events automatically when `CUTLASS_SYCL_PROFILING_ENABLED` is set |
| Profiling | [SGLKernelPerf.h](../../../src/sycl/SGLKernelPerf.h) (`SGL_KERNEL_PERF_SCOPE_EXT`, `SGL_KERNEL_PERF_SCOPE`, `SGL_KERNEL_PERF_BEGIN`/`END`) | `SGL_KERNEL_PERF_SCOPE_EXT(op, queue, bytes, flops)` compiles to `((void)0)` when profiling is off (no `#if` boilerplate); for macro overload variants use `_EXT` (2 variants) or `2`/`3` (multiple variants) |

---

## 2. Code Structure & Style

### Module layout
1. **Consolidate related ops into one `.cpp` by operator family** (e.g., `Activation.cpp`, `RMSNorm.cpp`) when they share validation, dispatch, or kernel skeletons. Do not force unrelated fusion families (e.g., DiT multi-norm chains in `rmsnorm_scale_gate.cpp` or LayerNorm in `ScaleResidualNormScaleShift.cpp`) or tiny ops with distinct namespaces/contracts (e.g., `rmsnorm_indexed_scale_shift.cpp` vs. `IndexedModulation.cpp`, where merging only saves ~26 KiB) into the same file; keep one operator family per branch/PR for easy review.
2. **Isolate internal code in an anonymous `namespace {}`**: Put kernel functors, traits, and internal launchers in `namespace {}`, exposing only `SGL_KERNEL_EXPORT` entry points in `namespace at::native::xpu`.
3. **Unify variants via `enum class OpKind` + `OpTraits<Kind>` and `Params` structs**:
   - Encode op metadata (`name`, `flops`, compile-time flags like `add_residual`, elementwise `apply()`, `kMaxVec`, `kSupportsEager`) in `OpTraits<Kind>` (and use sentinel `kHeadDim = 0` when unifying fixed-dim warp fast paths with a single dynamic CTA fallback).
   - Bundle shared kernel arguments into a trivially-copyable `*Params<scalar_t, index_t>` struct instead of repeating 15+ argument lists across Warp/CTA/Eager launchers.
   - Standardize kernel template parameter names on `scalar_t`, `dst_t`, and `index_t` (not ad-hoc `DType`/`DST_DTYPE`/`PosT`), and pair `Vec` ↔ `Val` helper names (`QuantizeVec` / `QuantizeVal`).
   - **Naming & comment conventions**:
     - Namespaces:
       - Public PyTorch-exported op entry points (`include/sgl_kernel_ops.h` & `.cpp` exports): `namespace at::native::xpu`.
       - `.cpp` internal kernels, traits, `Params`, and launchers: anonymous `namespace {}`.
       - Pure SYCL shared primitive headers (`SubGroupReduce.h`, etc., PyTorch-independent): `namespace sgl` (`sgl::subgroup_reduce_xor`, `sgl::SumOp`).
       - Pure SYCL domain/op core headers (`Conv1d.h`, etc.): one-level domain noun `namespace sgl::<domain>` (`sgl::conv1d`, `sgl::fp4`, `sgl::gdn`).
       - Never use underscores in namespace names (`sgl_sycl`, `sgl_conv1d`), never create bare global verb/generic namespaces (`reduce::`, `detail::`, `utils::`), and never duplicate function name prefixes in the namespace.
     - Macro variants: for overload-like macro variants, suffix `_EXT` when there are two variants (e.g., `SGL_KERNEL_PERF_SCOPE_EXT`), or `2` when there are multiple variants.
     - Vector aliases: use `Vec` when a kernel uses a single vector type (`iVec` for integer vectors); when mixing FP32 and BF16/FP16, use `fVec` and `bVec` (`half` also uses `bVec`).
     - Self-documenting `constexpr` names: write `kVecSize`, `kWorkGroupSize`, `kChannelsPerBlock`, `kChannelsPerSubGroup`, `kSlmElemsPerSubGroup` instead of terse `kVec`/`kWG`/`kBlockD`.
     - Boolean prefixes: `is_xxx` for parameter/input properties (`is_varlen`, `is_single_pass`, `is_spec`); `use_xxx` for runtime path selection (`use_fast_path`, `use_bdl_fast_path`).
     - Comments: no `// ===...===` divider banners (use concise `//` or `/* */`); align public entry tensor shape comments on `:`; indent multi-line `// [NB]:` comments with bullets (`-` / `*`) stating exact entry preconditions and why the fast kernel beats the fallback; organize complex kernels into `// Step 1:`, `// Step 2:`, `// Step 2.a:` stages; in fused headers, `[NB]` only lists which ops are fused and which core header is shared.
   - **Share device-side core headers across standalone and fused ops**: extract shared device math (e.g., `src/sycl/causal_conv1d.h` shared by standalone `causal_conv1d.cpp` and `gdn_attn/gdn_fused_conv1d.hpp`) instead of duplicating kernels or unfusing across an expensive intermediate DRAM round-trip.
   - Encapsulate arch-specific or dtype-bound behavior in **struct partial specializations** + arch constants (e.g., `QuantizeVec<dst_t, VEC, USE_XE35>`, `SiluMul<dst_t>`, `kDefaultSubGroupSize`, `kFP8SubGroupSize`) rather than scattering `#if SYCL_INTEL_TARGET == 35` blocks or extra `bool FAST_MATH` template flags.
   - Add a concise `/* [NB]: ... */` header comment right after `#include`s (before `namespace {`) for each consolidated `.cpp`:
     - State the primary input/output tensor shapes, explicitly calling out which dimensions are **parallel** vs. **serial/reduced**, plus key optimization points (e.g., 0 SLM, 0 WG barrier, Xe2 vs. Xe3P differences).
     - Express blocking / tiling as a two-step tensor transform (`view` then `transpose`), e.g.:
       `[M, K] -> view [M/BM, BM, K/BK, BK] -> transpose [M/BM, K/BK, BM, BK]` (or for `moe_sum`: `[T, K, H] -> view [T, K, H/(WG*VEC), WG, VEC] -> transpose [T, H/(WG*VEC), WG, K, VEC]`, parallel on `(T, H/(WG*VEC), WG)`, serial on `K`).
     - Document public `SGL_KERNEL_EXPORT` entry points at the top of each function with a brief formula + each input/output shape and preconditions.
     - **Never reference internal skill rule IDs** (such as `SO-1`, `SO-6`, `OP-7`) in source/test comments; explain the concrete engineering reason directly (e.g., `int64_t prevents 32-bit offset overflow`).
4. **Never use `at::opmath_type<scalar_t>` inside `SYCL_DISPATCH_*`**:
   - PyTorch's `at::OpMathType` specializes `at::Half` and `at::BFloat16`, **not** `sycl::half` or `sycl::ext::oneapi::bfloat16` — inside `SYCL_DISPATCH_*`, `at::opmath_type<scalar_t>` silently collapses to half precision!
   - Use explicit `float` for `V2` (FP32/FP16/BF16), or `std::conditional_t<std::is_same_v<scalar_t, double>, double, float>` for `V3`.
5. **Keep dispatch and macros clean and idiomatic**:
   - **Never write `std::integral_constant<...>{}` tag-dispatch lambdas** (`launch(std::integral_constant<uint32_t, 4>{})`): always use `DISPATCH_ALIGNED_VEC_SIZE` (for vector width), `SGL_DISPATCH_BOOL*` (for booleans), or a file-local `macro + switch` (for fixed constants like `wg_size`, `vecs_per_thread`, `group_size`); `#undef` file-local macros immediately after use.
   - `AT_DISPATCH_V2` requires `NAME` to be a compile-time `constexpr` string literal (e.g. `ApplyNorm ? "op_a" : "op_b"`, not a runtime `const char*`).
6. **Preserve API/registration & profiling hygiene**:
   - Export public C++ ops in `include/sgl_kernel_ops.h` and register in `src/torch_extension_sycl.cc` under `&at::native::xpu::<op>`.
   - **Never repeat `#if defined(CUTLASS_SYCL_PROFILING_ENABLED)` blocks per entry**: use `SGL_PERF_SCOPE(op, queue, bytes, flops)` or a single file-local macro (e.g., `QUANT_PERF_SCOPE(op, queue, in, out_q, out_s)`) that computes bytes/flops only when profiling is enabled and expands to `((void)0)` otherwise.

### Preconditions & boundaries
- Validate at the public entry and exit early on `numel() == 0` **after** checking shapes and dtypes so invalid empty tensors still fail fast. Keep `c10::DeviceGuard`, `CHECK_DEVICE` + same-device checks on `x`/state/optional metadata tensors (so CPU tensors cannot pass host pointers into XPU kernels), and bounds checks (e.g. `width in {2, 3, 4}`) on **every** launcher before indexing fixed-size stack arrays (`wt_s[4]`, `h[3]`); enforce real-model invariants (e.g., contiguous `weight`) at entry so redundant strides/flags can be removed from `Params`. Before replacing existing `TORCH_CHECK` messages with `CHECK_*` macros, check `tests/` for `pytest.raises(..., match=...)` assertions so negative tests do not break.
- **Avoid speculative `static_cast<int64_t>` inside tightly bounded loops**: when entry checks already prove a small bound (e.g., `hidden <= 8192`, `wg <= 1024`), do not clutter inner loop expressions with unnecessary casts.
- **Check SGLang CUDA/Triton parity before adding or keeping host-side guards**:
  - Do not add speculative `INT32_MAX` checks on impossible dimensions when kernel indices and grid ranges are 64-bit (`int64_t` / `size_t`, matching CUDA/Triton); only enforce 32-bit bounds when narrowing an outer index (`SO-4`).
  - Avoid unnecessary `at::assert_no_partial_overlap(output, input)` checks when matching CUDA/Triton elementwise wrappers that treat partial overlap as caller UB (`torch.empty_like(input)` or `inplace=True`), unless an explicit contract requires rejecting aliasing.
  - Whenever relaxing or omitting a legacy host check (e.g., overlap or 32-bit cap), declare the contract explicitly in a precondition comment at the C++ entry point and in the PR's *Assumptions and preconditions* section.

---

## 3. Shrinking AOT `.so` Size & Build Time

1. **Always dispatch vector width via `DISPATCH_ALIGNED_VEC_SIZE` / `DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2`**:
   - When dispatching inside an outer template function (e.g., `<kHeadDim, scalar_t>`), use `DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2(kMaxVec, vec, ...)`: Clang substitutes non-dependent `VEC_SIZE` into the callback during outer template instantiation *before* the inner generic-lambda `_max_vec` is evaluated, which triggers false `static_assert` errors with the original macro unless `if constexpr ((MAX_VEC) >= (W))` guards the macro directly.
   - For multi-operand mixed-dtype kernels, cap `MAX_VEC` by the widest element type on **both** host (`max_vec_size_for_bytes(std::max(a.element_size(), b.element_size()))`) and kernel (`std::min(max_vec_size<T>(), max_vec_size<P>())`): this prevents both dead `VEC=8` instantiations and illegal 32B loads (`aligned_vec<float, 8>`). E.g. in `ScaleResidualNormScaleShift.cpp`, combining this with `DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2` cut `19 -> 12` kernels (**-36.8%**) and `328.0 -> 246.3 KiB` unstripped (**-24.9%**).
   - **Decouple reduction width from elementwise vector width when bit-exact parity fixes the reduction tree**: in `rmsnorm_indexed_scale_shift.cpp`, Pass 1 keeps `aligned_vec<bf16, kVector>::load` (`kVector = 4`) to match PyTorch XPU's reduction tree, while Pass 2 (purely elementwise) upgrades freely to 16B `Vec = aligned_vec<bf16, VEC_SIZE>` (`VEC_SIZE ∈ {1, 4, 8}`), achieving **1.09x–1.29x speedup** on B60 while staying bit-exact. Never use `Vec::load` in the fixed-width Pass 1 loop (OOB when `VEC_SIZE == 1`, wasted/OOB read when `VEC_SIZE == 8`).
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
   - Fold power-of-2 dimension switches (e.g., 10-way `NUM_EXPERTS` `1..512` in `TopKSoftMax`/`TopKSigMoid`) into `LDG_PER_THREAD` (`{1, 2}` for 2B, `{1, 2, 4}` for 4B) via `DISPATCH_ALIGNED_VEC_SIZE` + runtime power-of-2 `threads_per_row` (bit shift/mask, no division): shrank `TopKSigMoid + TopKSoftMax` from `66 -> 22` kernels while speeding them up.
   - **Drop unused `fp32` completely and specialize fast kernels only on real-model hot axes**: when real models only run `bf16`/`fp16`, enforce `CHECK_DTYPES(..., at::kHalf, at::kBFloat16)` at entry and dispatch `SYCL_DISPATCH_FLOATING_TYPES_V1` across both fast and fallback paths (simplifies `SGL_DISPATCH_BOOL` cleanly); e.g., in `causal_conv1d.cpp`, specializing only `K == 4` for fast kernels and dropping `fp32` cut `49 -> 19` kernels (**-61.2%**) and `-46.8%` unstripped `.so` size (`692 -> 369 KiB`, `287 KiB` stripped).
   - **Watch out for runtime `if` instantiating dead arch templates**: writing `if (kFP8SubGroupSize == 16 && ...)` with a hardcoded `<16, 16>` call still instantiates dead `<16, 16>` kernels on Xe2 (`kFP8SubGroupSize == 32`). Pass arch constants directly (`<kFP8SubGroupSize, kV2FP8VecBytes>`) so C++ deduplicates identical instantiations, or guard with `if constexpr`.

---

## 4. XPU / Xe2 Performance Optimization Tips

1. **Respect the 16-byte (`kArchMaxVecBytes = 16`) vector width — and verify with controlled A/B**:
   - On Xe2 (BMG), 128-bit (16B) vector loads/stores (`aligned_vec<bf16/half, 8>` or `aligned_vec<float, 4>`) match LSC hardware transactions. 32B loads/stores degrade throughput (e.g. `ScaleResidualNormScaleShift` FP32 improved **1.35x–1.67x** moving from `vec=8` to `vec=4`).
   - Use `aligned_vec<T, N>::load` / `store` (`load_aligned` / `store_aligned`) rather than `sycl::vec::load/store`. **Why `sycl::vec::load/store` is slower under IGC** (verified with `IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=/tmp/igc_dump IGC_ShaderDumpRegex=<Kernel>` on `InklingSconv.cpp` `SaveWindowsPackedKernel`):
     - The SYCL front-end lowers `sycl::vec<uint32_t, 4>::load/store` into element-wise scalar `load/store i32, align 4` in `beforeUnification.ll`; IGC may coalesce the load into `load.ugm.d32x4.a64`, but leaves the store **scalarized as 4× `store.ugm.d32.a64`** using 4 separate 64-bit address registers.
     - Plain `struct` copies via `*reinterpret_cast<aligned_vec*>(ptr)` work when arithmetic sits between load and store, **but on pure copy kernels Clang folds a 16B `struct` load→store into `llvm.memcpy(..., 16, false)`**. Under IGC on Xe2 (verified on `UpdateSconvCachePackedKernel` / `GatherScatterPackedKernel`), `llvm.memcpy` emits a runtime pointer-order branch `if (src < dst)`: the `src < dst` arm uses `load.ugm.d32x4.a64` + `store.ugm.d32x4.a64`, while the `src >= dst` arm **falls back to 4× scalar `load.ugm.d32.a64` + 4× scalar `store.ugm.d32.a64`** (2–3× slower when `src` is allocated after `dst`). In `aligned_vec<T, N>::load/store`, use a native 16B vector type (`using raw_t = uint32_t __attribute__((vector_size(16)));`) with `__builtin_bit_cast` for `sizeof(T) * N == 16` so LLVM emits true vector load/store IR without `llvm.memcpy` (eliminates the branch and preserves full 128-bit `d32x4` throughput regardless of pointer order).
     - **Always run a controlled A/B benchmark** (toggling *only* `aligned_vec` vs `sycl::vec::load/store` with all other kernel code identical, and testing both `src < dst` and `src > dst` allocation orders for pure-copy kernels) to confirm the real gain on the target op: e.g. in `Quant.cpp`, A/B proved **+26%–33%** on bandwidth-bound `int8` (`1.33x`) and `mxfp4` (`1.26x`), while heavy SW `cutlass::float_e4m3_t` initially masked the memory gain until the conversion bottleneck was removed.
   - **Never put `if (aligned)` branches inside hot device loops** (doubles load/store instructions and GRF pressure), and avoid silent host `clone()`/`copy_()` fallbacks on 16B-aligned ops: enforce `CHECK_ALIGNMENT` at entry (PyTorch XPU allocator tensors are 512B-aligned), or use `get_vec_size` + `DISPATCH_ALIGNED_VEC_SIZE` when arbitrary unaligned slices must be supported.
   - For interleaved pair kernels (e.g., `[gate, up]` in `SwigluInterleavedKernel`), prefer **two 16B `Vec` loads** (`in_vec[2*i]`, `in_vec[2*i + 1]`) over one 32B `aligned_vec<T, 2*N>` load: it keeps memory accesses at 16B, reuses `get_vec_size(..., /*has_tail=*/true)`, and lets 16B/8B-aligned slices vectorize instead of falling back to scalar (+29% to +53% on BF16 slices).
2. **Eliminate device integer division (`int64_t` and inner-loop `%`)**:
   - Intel Xe GPUs have no native integer divide instruction: compile-time constant divisors fold to shifts/magic multiplies, runtime `uint32_t`/`int32_t` div lowers to ~15–30 instructions (`math.inv` approx), and **`int64_t` div/mod** expands to long software sequences that inflate GRF usage (caused **-10% to -31%** regressions in `Rope.cpp`, and **+5%–7.6%** gain in `FusedQIndexerRopeHadamardQuant` when narrowed to `uint32_t`).
   - **Priority ladder for runtime `/` and `%`**:
     1. **2D/3D `nd_item<2>` / `nd_item<3>`**: Prefer when splitting a 1D index into logical grid dims with trivial per-dim mapping or inside heavy loops (`RotaryEmbedding_3D`, `MRoPEKernel`).
     2. **`constexpr` / template**: Use when the divisor takes a small fixed set of values (`group_size`, `sub_group_size`, `VEC_SIZE`).
     3. **Host-precomputed `cutlass::FastDivmod`**: Use for runtime divisors in hot loops or persistent tile schedulers that cannot map to `nd_range` (e.g., `mla_tile_scheduler.hpp`, `xe_tile_scheduler.hpp`).
     4. **Incremental counter**: Replace `i / N` and `i % N` across contiguous loop iterations with carry-over `(row, col)` counters. **Never put runtime `%` inside `#pragma unroll` loops**: e.g., `(dim * 2) % rope_dim` in NeoX RoPE halved bandwidth; replace with `half_base = lane * elems - (first_half ? 0 : rope_dim / 2)` + `half_base + i` (**1.62x** speedup on `fused_inplace_qknorm_rope`).
     5. **Bounded `uint32_t` on cold paths (stop here)**: On memory-bound one-shot kernels (`~400 GB/s`), a single `uint32_t` `/` & `%` per sub-group costs only `0%–3.7%` vs `nd_item<2>`, while `nd_item<1>` avoids idle-lane waste for small/odd `num_heads` (`1..7`). Always guard the narrowing with a host `TORCH_CHECK(... <= UINT32_MAX)` (`SO-4`), and widen back to `int64_t` before any stride multiply or global pointer offset (`static_cast<int64_t>(idx) * stride`).
3. **SLM strategy — eliminate SLM + WG barriers when a row fits in 1 sub-group, and tune SLM properly when cross-SG sharing is required** (full architecture & checklist in [references/slm-optimization.md](references/slm-optimization.md)):
   - **0 SLM + 0 WG barrier first**: Intel Xe is GRF + 2D-block-load-centric (SLM shares SRAM/LSC `send` pipelines with L1 and has no `cp.async`/TMA or SLM→XMX path). Staging `<= 512` elements per row in SLM + WG barrier amplifies tail-latency stalls and caps occupancy on Xe2. Replacing SLM CTA paths with register-only `SG=32` (`16` elems/lane at `hd=512`, `4` elems/lane at `hd=128`) + sub-group XOR shuffles + 16B coalesced stores achieved massive gains:
     - `fused_q_norm_rope (hd=512)`: `162.5 -> 256.7 GB/s` (**1.58x**)
     - `FusedNormRopeFlashMLAKernel (hd=512)` (4-lane XOR reduction for 64-elem UE8M0 scales): **2.29x–5.20x** (`bs=4096` FP8 `212.7 -> 40.9 us`)
     - `FusedNormRopeIndexerKernel (hd=128)` (128-pt FWHT via 5 sub-group XOR butterflies, 0 SLM vs 3 SLM arrays + 8 barriers): **2.83x–3.75x** (`212 -> 56.6–74.6 us`).
   - **When SLM *is* justified** (wide rows `>= 2048` / small-batch decode needing cross-SG reduction, or genuine cross-SG tile reuse/transpose/epilogue): use SYCL 2020 `sycl::group_barrier(item.get_group())` (not legacy `item.barrier(...)`), skip SLM/barriers via `sycl::select_from_group` when `groups == 1`, issue 16B-vectorized/block SLM accesses (avoid scalar 2B `bf16` loops that IGC lowers to scattered 4B `send`s), pad or XOR-swizzle against 32-bank (4B) conflicts, union disjoint SLM buffers to protect L1/occupancy, and avoid staging non-shared global inputs through SLM.
   - Also drop redundant `sycl::group_barrier(sg)` around `sycl::permute_group_by_xor` (sub-group shuffles are implicitly synchronized).
   - **Eliminate idle-lane waste from CUDA warp-packed ports (`if (lane < G)`)**: CUDA often packs multiple rows into one 32-thread warp (`ROWS_PER_WARP = 32 / G`). If a SYCL port switches to 1 `SG=32` per row while keeping `if (lane < G)` (e.g., `G=8` on DeepSeek-V3 `moe_fused_gate`), 75% of SIMD lanes sit idle and live lanes carry 4x more registers. Split the row across all 32 lanes (`lanes_per_group = 32 / G`, `VPT = E / 32`) with coalesced 8B/16B loads and carry auxiliary payloads (e.g., unbiased weight) inside the argmax butterfly (`WeightedArgMaxOp`) so lane 0 writes directly without dynamic `sycl::select_from_group` or global read-back (**2.91x–3.76x** speedup on `moe_fused_gate`, `4096x256: 213 -> 73.3 us`).
   - **Use compile-time constant XOR masks (`16/8/4/2/1`) for sub-group butterflies**: replace runtime `for (mask = n/2; mask > 0; mask >>= 1) permute_group_by_xor(sg, v, mask)` with [SubGroupReduce.h](../../../src/sycl/SubGroupReduce.h) (`subgroup_reduce_xor` / `subgroup_reduce_xor_strided`), which guards constant masks by subgroup-uniform width/stride so IGC lowers each step to a single hardware swizzle without multiplying kernel instantiations (**1.65x–2.34x** speedup on `topk_sigmoid` / `topk_softmax`).
   - **Separate fast and cold/scalar kernels to avoid hidden GRF cliffs**: never inline a scalar fallback branch or cold-path local register array (e.g., `float wt_s[4][4]` = 32 GRFs) inside a fast kernel — IGC allocates registers for the whole function even when the cold arm is not taken, pushing occupancy over the 128-GRF cliff (`causal_conv1d` `decode_BLD` dropped `33 -> 26 us` and `gdn_fused_conv1d` gained `+10%` after splitting with `if constexpr (kFastK4)` and moving scalar tails to fallback kernels).
   - **Preserve low-occupancy fallback perf when pruning template axes**: when collapsing `template <int K>` into a runtime-`K` fallback to shrink `.so` size, keep an outside-the-loop `if (width == 4)` branch with unrolled FMA, `float` register state (avoiding per-step `bf16 -> f32` reloads), pointer increment, and `x_next` software-pipelined prefetch — zero extra template instantiations, yet eliminates 7–12% low-occupancy (`b=1`) regressions that large batches (`b >= 4`) mask (`Conv1d.cpp` Channel-Major `b1_s128: 75.1 -> 66.5 us`).
   - **Stride-3 (`[B, D, 3]`) bank-conflict-free SLM transpose**: for small-stride channel-last pools (like SGLang default `conv_state [slots, D, 3]`), using `kVecSize = 2` (64 channels/SG, `384 B/SG` SLM) with 4B `aligned_vec<T, 2>` vectorized SLM R/W gives stride-3 4B-bank spacing across lanes (`gcd(3, 32) = 1`, zero bank conflicts) and low GRF usage, lifting B60 decode bandwidth from `207 -> 520.4 GB/s` (**2.52x**).
   - **2D virtual tiling + lightweight halo snapshot for in-place prefill**: instead of `empty_like(x) + copy_ + state.clone()` (100% extra DRAM traffic), snapshot only `(K-1)` tile-boundary rows + initial state via a type-erased `SaveTileHaloKernel<uint16_t>` (~4.7% traffic), then run a software-pipelined `kVecSize = 4` tiled kernel in place (`144..229 -> 303..359 GB/s`, **1.33x–2.55x**).
   - **Parallelize independent steps, balance feature chunks, and eliminate `workspace.zero_()`**: lift independent `cache_steps` into 3D grid dims (`verify_tree`), split heavy dual-output chunks (`V+Z`) into balanced feature chunks, parallelize tiny per-token gate loops across all 64 WG lanes instead of `lid < 2`, and zero-fill chunk-padding tails inside the last tile to eliminate full-workspace `memset` calls.
   - **Check DRAM byte budgets before unfusing**: sharing a device-core header (`causal_conv1d.h`) removes duplication without forcing intermediate tensors (`mixed_qkv`, 268 MB) to round-trip through DRAM (`+1.07 GB` / `+2.2 ms` if unfused).
   - **Avoid dynamic indexing on local register arrays (GRF → scratch spill) and verify unroll/math occupancy impact**:
     - Writing `row_chunk[runtime_idx] = val` forces IGC to spill `row_chunk[]` to scratch memory; for small register arrays (`VPT <= 16`), replace with a `#pragma unroll` constant-index match (`for (int i = 0; i < VPT; ++i) if (i == target) row_chunk[i] = val;`). Also avoid taking the address of a local array (`reinterpret_cast<Vec*>(local_arr)`) when it is later dynamically indexed, as that breaks SROA.
     - Conversely, on kernels already near the GRF/occupancy cliff (e.g., two 32-element local arrays in `moe_fused_gate` fallback), unrolling 32-way clears or expanding `native::exp2` can push registers over the threshold and halve EU occupancy (`213 -> 364 us`); always A/B-benchmark large batches (`M = 1024..4096`).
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
   - **Replace heavy SW FP8/UE8M0/FP4 conversions with branchless bit-ops on Xe2**: generic `cutlass::float_e4m3_t(float)` / `c10::Float8_e4m3fn(float)` carries NaN/Inf/branch logic that can eat >50% of kernel time. For finite clamped values (`[-448, 448]`), reuse [QuantUtils.h](../../../src/sycl/QuantUtils.h) `cvt_float_to_fp8_e4m3`, `castToUE8M0`, and `invScaleUE8M0` (boosted `Quant.cpp` FP8 ops **1.7x–4.0x** on B60). Note: `sycl::native::exp`/`recip` is safe and faster for 4-bit MXFP4 fusion (`SiluMul<fp4_e2m1_tag>`), while 8-bit UE8M0 fusion requires full-precision `sycl::exp` to avoid flipping borderline power-of-2 scales.
6. **Watch register pressure vs. L2 cache residency (`CacheInputs` / `ITERS` & concurrent working set)**:
   - Caching full rows in thread registers (`vec_t reg[ITERS]`) saves a second DRAM read on decode and very large batches (`4096x2048`), but large `ITERS` (e.g. `ITERS = 8`, 128B/lane = ~32 GRFs) combined with small work-groups (`wg = 64`) can hurt by 7%–19% on L2-resident batches (`512/1024 x 4096/8192`) compared to a 2-pass `wg = 256` kernel that reloads from L1/L2.
   - **Watch aggregate concurrent working set against L2 size (18 MB on B60, 32 MB on Xe3P)**: even when a single row is small (e.g., 14 KiB), a `1 SG = 1 token` two-pass kernel puts ~1,280 concurrent tokens in flight (~26 MB read+write > 18 MB L2), causing Pass-2 DRAM reloads (`259 GB/s`). Switching wide rows (`hidden_dim >= 2048`) to `1 WG=256/token` with `CACHED_ITERS=4` register-only single-pass cache (`<= 8192`, 0 SLM) lifted `per_token_quant_fp8 (4096x7168)` from `259 -> 378 GB/s`.
   - Cap `kMaxNormCachedIters = 4` (`{1, 4, 0}`) or tune WG occupancy so register arrays never spill or starve EU threads.
7. **Fill the GPU on decode (small `num_tokens`, large `dim`) without regressing tiny latency-bound shapes**:
   - One-WG-per-row leaves `(gpu_subslice_count - num_tokens)` Xe-cores idle when `num_tokens` is small.
   - For pure elementwise ops (`ActivationAndMulKernel`), split long rows across multiple WGs along `range<2>(num_tokens, row_groups * wg_size)` when `num_tokens < 2 * gpu_subslice_count` and `bound > kMinVecsPerSplitWg`. Note that changing `>` to `>=` is a no-op if `bound / kMinVecsPerSplitWg == 1`, while shrinking `kMinVecsPerSplitWg` too far (e.g. `32`) hurts `1x14336`; also expect ~0.3 us multi-WG dispatch overhead on ~4–5 us small-batch shapes (`num_tokens ~ 16 < target_wgs`).
   - Balance `vec_size` narrowing between bandwidth-bound batches and latency-bound decode: keep wide `vec_size = 8` on large-batch `dim = 1024..4096` (do not shrink just because `dim / vec_size < 1024`), **but** shrink `vec_size` on tiny latency-bound launches (`num_tokens * (dim / vec_size) < target_wgs * 32` and `(dim / next_vec) <= max_wg`) so more active lanes hide heavy transcendental latency (`8x` unrolled `sycl::tanh` in `gelu_tanh` regressed `1x1024` to `0.63x` until `vec_size` shrank to `1`).
8. **Exact reduction-order matching & Clang `fp contract(off)` scope**:
   - When a fused kernel replaces a PyTorch eager BF16 chain bit-for-bit (e.g., `rmsnorm_scale_gate.cpp`, `fused_inplace_qknorm_rope(round_norm_before_rope=True)`), document the exact `torch-xpu` reduction tree (`kExactLanes`, chunk size, rounding points) and guard behind explicit preconditions.
   - **`#pragma clang fp contract(off)` is function-scoped**: when extracting a helper (e.g., `apply_eager_rope`) out of `operator()`, repeat `#pragma clang fp contract(off)` inside the helper itself or FMA contraction will re-enable on FP32 cache paths and break bit-exact parity.

---

## 5. Xe3P (CRI SKU4 & SKU1) Tuning Guide

Xe3P (`DPCPP_SYCL_TARGET=cri`, `SYCL_INTEL_TARGET == 35`) ships two distinct SKUs whose roofline inflection points differ dramatically from Xe2 (Arc Pro B60):

| Metric | Xe2 — Arc Pro B60 (BMG) | Xe3P — CRI SKU4 (`0x674F`) | Xe3P — CRI SKU1 (`0x674C`) |
|---|---|---|---|
| Target / Macro | `bmg` / `SYCL_INTEL_TARGET == 20` | `cri` / `SYCL_INTEL_TARGET == 35` | `cri` / `SYCL_INTEL_TARGET == 35` (`cute::is_cri_sku1`) |
| XeCores / Clock | 20 / ~2.4 GHz | 32 / **2.5 GHz** | 32 / **2.0 GHz** |
| GRF Modes | **256 GRF only** | 256 / 512 GRF (512 halves threads/EU) | 256 / 512 GRF (512 halves threads/EU) |
| L2 / DRAM BW | **18 MB** / **456 GB/s** | **32 MB** / **~1233 GB/s** (16 MSU) | **32 MB** / **>1233 GB/s** (20 MSU) |
| DPAS Peak (BF16 / 8b / 4b) | 98 / 197 / — TFLOPS | 300 / 600 / 1200 TFLOPS (`dpas_rate=1`) | 512 / 1024 / 2048 TFLOPS (`dpas_rate=2`) |
| FP32 Vector Peak | ~12.3 TFLOPS | ~20.5 TFLOPS | **~11.77 TFLOPS** |
| DPAS(BF16) : FP32 Vector | ~8 : 1 | ~14.6 : 1 | **~43.5 : 1** |
| Native ISA | `int8 x int4` DPAS; **no** FP8/FP4/BDPAS | Native FP8/FP4 DPAS + BDPAS; **no** `int8 x int4` DPAS; **no** FP8 E4M3 -> BF16 `fcvt` | Same as SKU4 |

### Key Xe3P optimization rules

1. **Avoid the SKU1 Vector Engine (XVE) bottleneck**:
   - On SKU1, DPAS throughput doubles while XVE (FP32 Softmax/Norm/Activation, INT32 address math, SW `fcvt`, EM `exp`/`rsqrt`) is *slower* than SKU4 (2.0 GHz vs 2.5 GHz; `DPAS:Vector ~ 43.5:1`).
   - **DPAS kernels**: never place heavy dequantization or complex Vector/EM work inside DPAS mainloops on SKU1 (offload FP8/MXFP8 dequant to pre-pass kernels when needed); prefer larger M×N tiles to amortize Softmax/Epilogue Vector overhead.
   - **FP8 quantization kernels**: whenever `SYCL_INTEL_TARGET == 35`, select `SG=16` (`kFP8SubGroupSize = 16`) and dispatch through a `QuantizeVec<cutlass::float_e4m3_t, VEC, true>` specialization calling `cute::Xe_Quantize_Optimized` (fused `mul + F32->HF + fcvt HF->E4M3`), offloading conversion from XVE across all FP8 ops (`v1`, `v2`, `per_token_quant_fp8`, `per_tensor_quant_fp8`).
   - Replace `log2`/`exp2`/`fdiv` with bit-ops (`castToUE8M0`, `invScaleUE8M0`, FP4 exponent extraction) and use `sycl::native::exp2` / `sycl::native::exp` where the op's precision contract allows.
2. **Keep bandwidth-bound SIMT kernels in 256-GRF mode**:
   - Decode, RMSNorm, RoPE, Quant, and GDN Decode do not use DPAS; SKU1 has no compute advantage over SKU4 and needs maximum bytes-in-flight to saturate >1233 GB/s DRAM (~4000-cycle latency).
   - Keep per-lane register caches `<= 64B/lane` (within 256 GRF) so threads/EU occupancy does not drop by 2x into 512-GRF mode.
3. **Runtime SKU1 vs. SKU4 dispatch**:
   - Standard SYCL queries (`max_compute_units`, `global_mem_cache_size`, `max_clock_frequency`) do **not** expose `dpas_rate` or actual DRAM bandwidth. When host-side SKU differentiation is needed, query `sycl::ext::intel::info::device::device_id` (`0x674C` for SKU1 vs `0x674F` for SKU4).

---

## 6. Verification Checklist for Refactor & Optimization PRs

1. **Static & rule gates**:
   - `python3 .claude/skills/op-coding-rules/scan_op_rules.py --diff main` → 0 unexpected hits.
   - `python3 .claude/skills/stride-overflow-safety/scan_stride_overflow.py --diff main` → 0 hits.
   - `pre-commit run --files $(git diff --name-only main...HEAD)` → clean.
2. **Binary & kernel footprint (compare against `main` on the same build flags)**:
   - Record unstripped (`build/src/libsgl-ops-sycl-*.so`) and stripped (wheel `_xe20/*.so` or `strip`) byte sizes together with the exact toolchain and flags (`torch` version, `icpx` version, `USE_SYCL_JIT`, `DPCPP_SYCL_TARGET`), since different `torch`/`icpx` versions shift `.so` sizes by ~1–2%.
   - Record `readelf -p .tgtsym <so> | grep -cE '^\s*\['` to confirm dead kernel instantiations were actually pruned.
3. **Correctness, alignment & downstream checks**:
   - Run all affected pytest suites (`pytest -q tests/test_*.py`), including `0`-element tensors, odd tails, and **every** `vec_size` alignment tier (`32B/16B`, `8B` `kMaxVec/2`, and unaligned `N=1` scalar), and confirm every modified/expanded test file is registered in `tests/run_suite.py` so per-commit CI actually executes it.
   - **Audit stateful / speculative-decode paths explicitly**: existing unit suites often only test `num_spec_decodes == 0`; whenever rewriting a kernel touching `spec_state_indices` / `num_accepted_tokens`, verify per-prefix checkpointing (`cache_indices[b, t]` for every `t`, not only the last column) and add a multi-round partial-acceptance test across all state layouts (`BLD`/`BDL`).
   - **Accumulate test references in FP32**: for FP16/BF16 kernels, run reference ops (`F.conv1d`, etc.) in `float32` and cast back to `dtype_in` rather than running `F.conv1d` in `fp16` (which varies across PyTorch/oneDNN versions on cancellation-sensitive elements).
   - If modifying activation math built-ins, also run downstream fused-vs-unfused quantization checks (e.g., `bench_per_token_group_quant_8bit_v2.py` `calculate_diff`) to catch UE8M0 scale boundary shifts early.
   - Derive every new tolerance from output dtype ULP + intermediate math error, and verify sensitivity against an injected bug.
4. **Benchmark sweep (same device & driver, before vs. after `main`)**:
   - Cover decode (`batch = 1..20`), L2-resident medium batches (`128..1024`), and DRAM-resident large shapes (`4096..16384`), plus unaligned view slices if vector alignment logic changed — and **always A/B-benchmark both primary and fallback layouts** (e.g., both Token-Major and Channel-Major `b=1` prefill) so fallback regressions are caught before review.
   - Watch out for benchmark bugs when refactoring (e.g., `.clone()` inside the timed lambda, wrong 1D weight byte counts, L2-resident runs masquerading as DRAM bandwidth, or concurrent `pytest`/GPU processes distorting timings), and cross-check summary metrics for arithmetic consistency (e.g. mean latency change vs mean bandwidth change).
   - **Environment note**: Build with `source /opt/intel/oneapi/setvars.sh` + `USE_SYCL_JIT=ON`, then run `pytest` and benchmarks either in a clean shell without `setvars.sh` (for pure AOT tests) or, when a benchmark compiles JIT kernels at runtime (`bench_jit_*.py` needing `icpx` in `PATH`), source `setvars.sh` and prepend `$CONDA_PREFIX/lib` to `LD_LIBRARY_PATH` so conda's `libur_loader`/`libsycl` avoids `urGraphGetIdExp` symbol collisions.
5. **PR title, description style & placeholder sync before requesting review**:
   - **Title**: Follow the refactor series numbering `[Refactor][Perf][K/N] <concise change> (-X% kernels, -Y% .so, Zx speedup)` and apply `run-ci` (+ `perf` when performance-relevant).
   - **Lead `## Summary` with a compact scorecard table + bullets (no wall-of-text or AI filler)**:
     - Top table: `Source files / LOC`, `AOT .so unstripped`, `AOT .so stripped`, `.tgtsym kernels`, and headline `Perf` vs. `main`.
     - Immediately below the table, use **concise bullet points** (bold lead-in per optimization/structural point) instead of dense paragraphs so reviewers can scan what changed and why in seconds.
     - Under `## Validation`, include complete before/after benchmark tables (plus controlled A/B results when changing `sycl::vec` -> `aligned_vec` or math paths) with exact device, `torch`, and `icpx` versions.
   - Verify `gh pr view <num> --json body -q .body` contains **zero** `<!-- AUTHOR: ... -->` placeholders before marking ready or requesting review; never reply `"Filled in ..."` on a thread without updating the actual PR body (if `gh pr edit --body-file` hits classic Projects deprecation errors, update via `gh api -X PATCH repos/<owner>/<repo>/pulls/<num> --input -` and re-read to verify).
   - After every follow-up commit, re-sync `git diff --numstat`, test counts, tolerance formulas / max observed errors, `.so` sizes, and benchmark tables in the PR body to the exact HEAD commit, and explicitly note any side cleanups or tolerance changes in touched `benchmark/` or `tests/` files.
