/*************************************************************************
 * Copyright (c) 2026, ByteDance Ltd. & Advanced Micro Devices, Inc.
 * Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * 
 * Modified by Hygon Information Technology Co., Ltd., 2026.
 *
 * Flux fused communication + GEMM API for Transformer Engine.
 *
 * Mirrors the role of comm_gemm.h (cuBLASMp): TE exposes stable entry points;
 * implementation lives in flux_comm_gemm.cpp and calls ByteDance Flux
 * (AGGemm / GemmRS), matching flux-develop-dtk/test/cpp_test.
 *
 * Requires ROCm and NVTE_WITH_CUBLASMP=ON at CMake configure time.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_FLUX_COMM_GEMM_H_
#define TRANSFORMER_ENGINE_FLUX_COMM_GEMM_H_

#include "transformer_engine.h"
#include "comm_gemm.h"

#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <c10/util/intrusive_ptr.h>
#include <functional>

namespace transformer_engine {

// Training contexts retain the caller's GPU group, independently of the C API cache.
NVTECommGemmCtx *create_flux_overlap_ctx(c10d::ProcessGroup *group, int nranks, int rank);

/*! \brief Opaque context for Flux comm+GEMM (holds ProcessGroup and caches). */
struct NVTEFluxCommGemmCtx;

/*! \brief Create Flux comm-GEMM context.
 *
 *  \param[in] process_group  PyTorch NCCL process group (same pattern as cpp_test).
 *  \param[in] nnodes         Number of nodes (often 1 for single-node).
 *  \param[in] stream         Execution stream with legacy default-stream ordering, owned by the caller.
 */
NVTEFluxCommGemmCtx *nvte_flux_comm_gemm_ctx_create(
    c10::intrusive_ptr<c10d::ProcessGroup> process_group, int32_t nnodes, cudaStream_t stream);

/*! \brief Destroy context. */
void nvte_flux_comm_gemm_ctx_destroy(NVTEFluxCommGemmCtx *ctx);

// Public C API only. Uses the caller's RCCL communicator and the original
// column-major A/B order, without entering a same-format Flux kernel.
void mixed_fp8_comm_gemm(NVTEFluxCommGemmCtx *ctx, ncclComm_t comm, bool all_gather,
                         int64_t m, int64_t n, int64_t k, NVTETensor a, NVTETensor b,
                         NVTETensor d, NVTETensor bias, NVTETensor pre_act_out,
                         cudaStream_t main_stream);

/*! \brief AllGather + GEMM, same tensor roles as \ref nvte_all_gather_gemm.
 *
 *  Layout matches flux-develop-dtk test/cpp_test/ag_test/main.cpp (row-major buffers):
 *  - Local \p a: shape (m/world_size, k), or (k, m/world_size) if \p transa.
 *  - Local \p b: if \p transb is false, shape (n/world_size, k); if true, (k, n/world_size).
 *  - Local \p d: shape (m, n/world_size)
 *  - \p transb maps to Flux transpose_weight (memory layout of B, not cuBLAS op(B)).
 *
 *  Pass FP32 scales for FP8. Flux validates supported operand dtypes and layouts.
 *  FP16/BF16 forward: optional feature bias, then GELU if \p pre_act_out is present.
 */
void nvte_flux_all_gather_gemm(NVTEFluxCommGemmCtx *ctx, int64_t m, int64_t n, int64_t k,
                               const NVTETensor a, const NVTETensor b, const NVTETensor d,
                               const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                               bool transb, bool grad, bool accumulate, int comm_sm_count,
                               cudaStream_t main_stream, const float *input_scale = nullptr,
                               const float *weight_scale = nullptr,
                               const float *output_scale = nullptr, int quant_mode = 0,
                               NVTETensor gathered = nullptr,
                               const std::function<void(const at::Tensor &)> &consume = {});

/*! \brief GEMM + ReduceScatter, same roles as \ref nvte_gemm_reduce_scatter.
 *
 *  Layout matches test/cpp_test/rs_test/main.cpp (row-major buffers):
 *  - Local \p a: shape (m, k/world_size), or (k/world_size, m) if \p transa.
 *  - Local \p b: if \p transb is false, shape (n, k/world_size); if true, (k/world_size, n).
 *  - Local \p d: shape (m/world_size, n), receives the reduced-scattered result.
 *  - FP16/BF16 forward bias and optional GELU are applied after reduction.
 *  - \p transb maps to Flux transpose_weight (memory layout of B, not cuBLAS op(B)).
 *
 *  FP8 requires matching input/weight dtypes, transb=false, and scale pointers.
 */
void nvte_flux_gemm_reduce_scatter(NVTEFluxCommGemmCtx *ctx, int64_t m, int64_t n, int64_t k,
                                    const NVTETensor a, const NVTETensor b, const NVTETensor d,
                                    const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                                    bool transb, bool grad, bool accumulate, int comm_sm_count,
                                    cudaStream_t main_stream, const float *input_scale = nullptr,
                                    const float *weight_scale = nullptr,
                                    const float *output_scale = nullptr, int quant_mode = 0,
                                    at::Tensor *owned_output = nullptr);

// Shared dispatch for preallocated outputs and the PyTorch owning return path.
void dispatch_flux_ag(NVTECommGemmCtx *ctx, int64_t m, int64_t n, int64_t k,
                      NVTETensor a, NVTETensor b, NVTETensor d, NVTETensor bias,
                      NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                      bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                      NVTETensor gathered,
                      const std::function<void(const at::Tensor &)> &consume = {});

void dispatch_flux_rs(NVTECommGemmCtx *ctx, int64_t m, int64_t n, int64_t k,
                      NVTETensor a, NVTETensor b, NVTETensor d, NVTETensor bias,
                      NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                      bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                      at::Tensor *owned_output);

/*! \brief Inject an existing torch.distributed ProcessGroup for TE flux to reuse.
 *
 *  By default, the first call to \ref nvte_comm_gemm_ctx_create on a build with
 *  ROCm and NVTE_WITH_CUBLASMP=ON will spin up its own TCPStore + ProcessGroupNCCL on
 *  MASTER_ADDR / NVTE_FLUX_MASTER_PORT (falls back to MASTER_PORT, then 29501). Subsequent ctx_creates
 *  reuse the cached PG.
 *
 *  Call this *before* the first \ref nvte_comm_gemm_ctx_create to supply your
 *  own PG instead — e.g. when the host process has already initialised
 *  torch.distributed via torchrun and wants TE to avoid a second rendezvous.
 *  Passing a null intrusive_ptr resets the cache.
 *
 *  Only available in Flux builds. Not thread-safe.
 */
void nvte_comm_gemm_set_flux_process_group(c10::intrusive_ptr<c10d::ProcessGroup> pg);

}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_FLUX_COMM_GEMM_H_
