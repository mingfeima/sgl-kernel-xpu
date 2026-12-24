# Intel XPU SLM Optimization Guide (Xe2 / Xe3P)

This reference supplements [xpu-kernel-optimization](../SKILL.md) Section 4.3. It explains **when to eliminate SLM completely** vs. **when SLM is genuinely justified and how to write fast SLM kernels on Intel Xe GPUs** without falling into CUDA-port anti-patterns.

---

## 1. Hardware Reality: Why Intel Xe Is Not CUDA SMEM

Intel Xe SLM is **not** "broken hardware"—its peak on-chip bandwidth is high when bank-conflict-free and vectorized. However, Intel Xe's microarchitecture has a fundamentally different cost model from NVIDIA's SMEM-centric design:

| Dimension | NVIDIA (Ampere / Hopper) | Intel Xe (PVC / Xe2 BMG / Xe3P CRI) |
|---|---|---|
| Architectural center | **SMEM-centric** (compact RF + fast `LDS`/`STS`, `cp.async`/TMA, `wgmma` reads SMEM directly) | **GRF + 2D Block Load-centric** (huge GRF up to 512 KB/Xe-core; `lsc_load_2d` loads Global/L2/L1 straight into GRF; XMX/DPAS reads **GRF only**) |
| Global → Shared path | Hardware async (`cp.async` / TMA) bypasses registers | Always passes through **GRF** (`Global → GRF → SLM`), doubling LSC/register traffic |
| On-chip SRAM sharing | Configurable L1/SMEM split | **SLM and L1 share the same SRAM pool and LSC `send` pipeline**; larger SLM shrinks L1 and competes for LSC `send` slots |
| Barrier & access mechanism | Dedicated low-latency SMEM pipe | SLM reads/writes and WG barriers are **LSC/Gateway `send` messages** (not single-cycle register ops) |
| Compiler tolerance | NVCC/PTXAS aggressively coalesces & schedules SMEM | **IGC is unforgiving**: unvectorized or aliased SLM accesses easily degrade into scattered 4B `send` messages and conservative SWSB stalls |

**Key takeaway**: Mechanical CUDA ports (`Global → SLM → barrier → Reg`) are the #1 reason SLM looks "horribly slow" on Intel XPU. Do not treat existing PyTorch/IPEX-XPU/SYCL-TLA code as an ideal baseline—judge against the Xe hardware model above.

---

## 2. Decision Matrix: 0 SLM vs. Minimal SLM vs. Tiled SLM

| Scenario | Recommended Strategy | Why |
|---|---|---|
| **Row / group fits in 1 sub-group (`SG=16` or `SG=32`)** and fits in GRF budget (`<= 64B/lane` on Xe2/Xe3P) with enough rows to fill Xe-cores (e.g., group quant `gs=32..128`, QK-Norm+RoPE `hd<=512`, `per_token_quant` `hidden<2048`, small-E MoE router/topk) | **0 SLM + 0 WG barrier** (1 SG or sub-warp per row; `SubGroupReduce.h` XOR butterflies) | Eliminates WG barrier tail-latency stalls, SLM round-trip `send` overhead, SLM/barrier occupancy caps, and allows independent SGs in the same WG to hide each other's DRAM latency |
| **Wide row (`hidden_dim >= 2048`)** or **small batch decode (`num_tokens < XeCores`)** where 1 SG/row either blows GRF budget, overflows L2 aggregate working set, or underfills Xe-cores | **1 WG/row with minimal SLM** (only `num_sgs` floats—e.g. 32B–64B—for cross-SG reduction, or register-cached single-pass `CACHED_ITERS <= 4`) | Keeps inputs in GRF/L1/L2 instead of staging full rows in SLM; pays only a tiny cross-SG reduction |
| **True cross-SG data reuse** (e.g., GEMM/FMHA epilogue, multi-SG tile transpose, cross-SG histogram/prefix-sum/sorting where data cannot stay in one SG's GRF) | **Tiled SLM** following the mandatory rules in Section 4 below | SLM traffic is amortized over high arithmetic intensity or cross-SG reuse |

---

## 3. Why Multi-SG + SLM + WG Barrier Hurts Light / Row-Wise Kernels

When a kernel that fits in 1 SG instead uses a full WG (e.g., 256 threads) + SLM + WG barrier:

1. **WG barrier tail-latency amplification**: If any single SG in the WG hits an L2/HBM miss, all other SGs stall at the barrier. With 1 SG/row and 0 WG barriers, multiple SGs packed in the same WG execute completely independently—the hardware scheduler hides memory latency across SGs seamlessly.
2. **Fixed `send` round-trip latency**: A classic cross-SG reduction (`SG reduce → lane 0 writes SLM → barrier → SG0 reduces & writes SLM → barrier → broadcast`) pays two Gateway barriers + SLM `send` round-trips, which dominates short memory-bound kernels (`gs=128` quant, `hd=128` norm/rope).
3. **Hidden occupancy caps**: Hardware allocates SLM in coarse granules (e.g., 4 KB aligned) and has a finite number of barrier slots per Xe-core. Even a tiny `local_accessor` (or implicit SLM from `sycl::reduce_over_group(work_group, ...)`) can cap resident WGs.
4. **Vectorization & lane-utilization loss**: Forcing a wide WG onto a small group (`gs=128`) either leaves lanes idle in branches or narrows loads below 16B.
5. **Default global fence**: Bare `item.barrier()` defaults to `fence_space::global_and_local`, injecting an unnecessary global memory fence on every SLM sync.

---

## 4. Mandatory Rules When SLM *Is* Justified

If your kernel genuinely requires cross-SG data sharing via SLM, enforce all six rules:

1. **Always use SYCL 2020 `sycl::group_barrier(item.get_group())` instead of legacy `item.barrier(...)`**:
   - Prefer `sycl::group_barrier(item.get_group())` over SYCL 1.2.1's `item.barrier(sycl::access::fence_space::local_space)`. For single sub-group reductions (`groups == 1`), broadcast directly with `sycl::select_from_group` to skip SLM and barriers completely.
   - Never add `sycl::group_barrier(sg)` around `sycl::permute_group_by_xor`—sub-group shuffles are implicitly synchronized.
2. **Use wide coalesced accesses (16B `aligned_vec` or block loads/stores)**:
   - Avoid scalar `bf16` (2B) or uncoalesced `float` SLM reads/writes inside inner loops; IGC often lowers them to scattered 4B `send` messages that saturate the LSC `send` queue (4x–8x slowdown).
   - Pack/stage in registers and issue 16B-aligned vector/block SLM transfers wherever layout permits.
3. **Eliminate 32-bank conflicts (4B dword-interleaved banks)**:
   - Intel Xe SLM is organized into 32 banks of 4B (dword) stride. Power-of-2 column strides (e.g., `smem[row][col]` with stride 32 or 64 dwords) cause 16-way or 32-way bank conflicts on transposed accesses.
   - Fix with **padding** (e.g., `+1` or `+4` dwords depending on vector width) or **XOR swizzling** (`col ^ (row & mask)`).
   - **Prefer XOR swizzle over padding when SLM sits on an exact 4 KiB allocation boundary** (e.g., per-SG radix histograms `32 SG x 256 x 4B = 32 KiB` in `Sampling.cpp`): adding `+1` padding crosses into the next 4 KiB granule and can hurt occupancy, whereas `bucket ^ (sg_id & 31)` (inverse `bin ^ (s & 31)` on reduce) spreads cross-SG hits at zero extra SLM bytes. When each SG exclusively owns its histogram slice and lanes merge in-SG (`reduce_over_group` / `group_ballot` + `popcount`), write with plain `+=` instead of SLM atomics (measured **1.06x** geomean on `top_p_renorm_probs`, **1.25x** / up to **1.68x** on `top_k_renorm_probs` on B60).
4. **Budget SLM against the shared L1/SLM SRAM pool and occupancy**:
   - Keep per-WG SLM as small as possible (union disjoint phases into one shared buffer, e.g. mainloop vs. epilogue) so you do not evict L1 or drop resident WGs per Xe-core below the latency-hiding threshold.
   - On Xe3P, also watch GRF mode: staging large SLM address/data buffers in registers can push a SIMT kernel from 256-GRF into 512-GRF mode, halving EU thread occupancy.
5. **Avoid hidden SLM in generic SYCL work-group collectives**:
   - `sycl::reduce_over_group(item.get_group(), ...)` allocates internal SLM and barriers conservatively. When only a scalar reduction across `num_sgs` sub-groups is needed, compare against an explicit 1-scalar-per-SG SLM reduction with `SubGroupReduce.h` + `fence_space::local_space` (or eliminate cross-SG reduction altogether via 1 SG/row).
6. **Do not stage global inputs through SLM without cross-SG reuse**:
   - If each thread/SG only reads its own elements (even across two passes), keep them in GRF (`<= 64B/lane`) or rely on L1/L2 cache reload—never bounce `Global → GRF → SLM → GRF` for data that isn't shared across sub-groups.

---

## 5. Quick Audit Checklist for Existing SLM Kernels

When refactoring or reviewing a kernel that allocates `sycl::local_accessor` / SLM:

- [ ] Can each row/group fit in 1 `SG=16` or `SG=32` within `<= 64B/lane` GRF? If yes, replace with **0 SLM + 0 WG barrier**.
- [ ] Does the kernel use SYCL 2020 `sycl::group_barrier(item.get_group())` (not legacy `item.barrier(...)`), and skip SLM/barriers via `sycl::select_from_group` when `groups == 1`?
- [ ] Are there any redundant `group_barrier(sg)` calls around `permute_group_by_xor`?
- [ ] Are SLM accesses 16B-vectorized (no scalar 2B `bf16` loops) and free of 32-bank conflicts (padded or XOR-swizzled)?
- [ ] Are disjoint SLM buffers unioned, and is per-WG SLM small enough not to starve L1 / resident WGs?
- [ ] A/B benchmark across **decode** (small batch), **L2-resident**, and **DRAM-resident** shapes—do not assume removing or adding SLM helps all regimes equally.
