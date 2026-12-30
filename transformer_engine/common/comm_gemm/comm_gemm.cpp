/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 *
 * Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Modified by Hygon Information Technology Co., Ltd., 2026.
 ************************************************************************/

#include "transformer_engine/comm_gemm.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../common.h"
#include "../util/logging.h"
#if defined(USE_ROCM) && defined(NVTE_WITH_CUBLASMP)
#include <transformer_engine/flux_comm_gemm.h>
#include <torch/version.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>
#if __has_include(<torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>) && defined(USE_C10D_NCCL)
#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>
#define TE_FLUX_HAS_PG_NCCL 1
#else
#define TE_FLUX_HAS_PG_NCCL 0
#endif
#include <chrono>
#include <cstdlib>
#endif

#ifdef NVTE_WITH_CUBLASMP

#ifndef USE_ROCM
#include <cublasmp.h>
#endif

using namespace transformer_engine;

#ifdef USE_ROCM
// Set NVTE_LOG_COMM_GEMM_FLUX=1 to print Flux dispatch trace to stderr (all ranks).
#define NVTE_COMM_GEMM_FLUX_LOG(fmt, ...)                                                         \
  do {                                                                                           \
    const char* _nvte_flux_log_env = std::getenv("NVTE_LOG_COMM_GEMM_FLUX");                       \
    if (_nvte_flux_log_env != nullptr && _nvte_flux_log_env[0] != '\0' &&                        \
        _nvte_flux_log_env[0] != '0') {                                                          \
      fprintf(stderr, "[NVTE comm_gemm][Flux] " fmt, ##__VA_ARGS__);                             \
      fflush(stderr);                                                                            \
    }                                                                                            \
  } while (0)
#endif

namespace {

#ifdef USE_ROCM
#if !defined(TORCH_VERSION_MAJOR) || !defined(TORCH_VERSION_MINOR)
#define TE_FLUX_C10D_LEGACY_TCPSTORE 1
#elif (TORCH_VERSION_MAJOR > 2) || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 7)
#define TE_FLUX_C10D_LEGACY_TCPSTORE 0
#else
#define TE_FLUX_C10D_LEGACY_TCPSTORE 1
#endif
#endif

// TODO: log warnings on failures of the *Destroy calls below, once TE has such ability.
// For now, just silently ignoring the errors, since the only diag available in TE is throwing
// exceptions, but these calls will typically be made from destructors, so cannot throw.

template <typename HandlePtr, typename CreateFn, typename DestroyFn, typename... Args>
auto CreateWithCudaCheck(CreateFn create_fn, DestroyFn destroy_fn, Args&&... args) {
  using Handle = std::remove_pointer_t<HandlePtr>;
  HandlePtr raw{};
  NVTE_CHECK_CUDA(create_fn(&raw, std::forward<Args>(args)...));
  return std::unique_ptr<Handle, DestroyFn>(raw, destroy_fn);
}

using CudaStream =
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)>;

CudaStream CudaStreamCreate() {
  return CreateWithCudaCheck<cudaStream_t>(cudaStreamCreate, cudaStreamDestroy);
}

#ifndef USE_ROCM
using CudaEvent = std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(&cudaEventDestroy)>;

CudaEvent CudaEventCreate(unsigned flags) {
  return CreateWithCudaCheck<cudaEvent_t>(cudaEventCreateWithFlags, cudaEventDestroy, flags);
}

template <bool raw_last, typename HandlePtr, typename CreateFn, typename DestroyFn,
          typename... Args>
auto CreateWithCublasMpCheck(CreateFn create_fn, DestroyFn destroy_fn, Args&&... args) {
  using Handle = std::remove_pointer_t<HandlePtr>;
  HandlePtr raw{};
  if constexpr (raw_last) {
    NVTE_CHECK_CUBLASMP(create_fn(std::forward<Args>(args)..., &raw));
  } else {
    NVTE_CHECK_CUBLASMP(create_fn(&raw, std::forward<Args>(args)...));
  }
  return std::unique_ptr<Handle, DestroyFn>(raw, destroy_fn);
}

using CublasMp =
    std::unique_ptr<std::remove_pointer_t<cublasMpHandle_t>, decltype(&cublasMpDestroy)>;

CublasMp CublasMpCreate(cudaStream_t stream) {
  return CreateWithCublasMpCheck<false, cublasMpHandle_t>(cublasMpCreate, cublasMpDestroy, stream);
}

using CublasMpGrid =
    std::unique_ptr<std::remove_pointer_t<cublasMpGrid_t>, decltype(&cublasMpGridDestroy)>;

CublasMpGrid CublasMpGridCreate(int64_t nprow, int64_t npcol, cublasMpGridLayout_t layout,
                                ncclComm_t comm) {
  return CreateWithCublasMpCheck<true, cublasMpGrid_t>(cublasMpGridCreate, cublasMpGridDestroy,
                                                       nprow, npcol, layout, comm);
}

using CublasMpMatrixDesc = std::unique_ptr<std::remove_pointer_t<cublasMpMatrixDescriptor_t>,
                                           decltype(&cublasMpMatrixDescriptorDestroy)>;

CublasMpMatrixDesc CublasMpMatrixDescCreate(int64_t m, int64_t n, int64_t mb, int64_t nb,
                                            int64_t rsrc, int64_t csrc, int64_t lld,
                                            cudaDataType_t type, cublasMpGrid_t grid) {
  return CreateWithCublasMpCheck<true, cublasMpMatrixDescriptor_t>(
      cublasMpMatrixDescriptorCreate, cublasMpMatrixDescriptorDestroy, m, n, mb, nb, rsrc, csrc,
      lld, type, grid);
}

using CublasMpMatmulDesc = std::unique_ptr<std::remove_pointer_t<cublasMpMatmulDescriptor_t>,
                                           decltype(&cublasMpMatmulDescriptorDestroy)>;

CublasMpMatmulDesc CublasMpMatmulDescCreate(cublasComputeType_t compute_type) {
  return CreateWithCublasMpCheck<false, cublasMpMatmulDescriptor_t>(
      cublasMpMatmulDescriptorCreate, cublasMpMatmulDescriptorDestroy, compute_type);
}
#endif

#ifdef USE_ROCM
// Process-wide cache for the flux ProcessGroup.  Reused across every
// nvte_comm_gemm_ctx_create call so we only pay the TCPStore + ProcessGroupNCCL
// rendezvous cost once per process (otherwise repeated test fixtures, multi-ctx
// users, or training loops would re-bind port 29501 and stall).  May be set
// externally via nvte_comm_gemm_set_flux_process_group() so callers that have
// already initialised torch.distributed (e.g. torchrun + python) can hand TE
// their existing PG instead of TE creating a second one.
// Not thread-safe: TE expects single-threaded setup, like the rest of the API.
struct FluxGroupCache {
  c10::intrusive_ptr<c10d::ProcessGroup> pg;
  bool owned = false;
};

FluxGroupCache& flux_process_group_cache() {
  static FluxGroupCache cache;
  return cache;
}

c10::intrusive_ptr<c10d::ProcessGroup> create_flux_process_group(int rank, int world_size) {
  auto& cached = flux_process_group_cache().pg;
  if (cached) {
    NVTE_CHECK(static_cast<int>(cached->getRank()) == rank &&
                   static_cast<int>(cached->getSize()) == world_size,
               "Flux: cached ProcessGroup has rank/size (",
               static_cast<int>(cached->getRank()), "/",
               static_cast<int>(cached->getSize()),
               ") different from requested (", rank, "/", world_size,
               ").  Either reset it via nvte_comm_gemm_set_flux_process_group(nullptr) "
               "or call nvte_comm_gemm_ctx_create with matching dimensions.");
    NVTE_COMM_GEMM_FLUX_LOG("create_flux_process_group: reusing cached PG rank=%d world=%d\n",
                            rank, world_size);
    return cached;
  }

  const char* addr_env = std::getenv("MASTER_ADDR");
  std::string master_addr = addr_env ? addr_env : "127.0.0.1";
  const char* port_env = std::getenv("NVTE_FLUX_MASTER_PORT");
  if (port_env == nullptr) port_env = std::getenv("MASTER_PORT");
  int master_port = port_env ? std::stoi(port_env) : 29501;
  c10::intrusive_ptr<c10d::Store> store;
  c10::intrusive_ptr<c10d::ProcessGroup> pg;

#if TE_FLUX_C10D_LEGACY_TCPSTORE
  store = c10::make_intrusive<c10d::TCPStore>(master_addr, master_port, world_size,
                                               /*isServer=*/(rank == 0));
  auto options = c10::make_intrusive<c10d::ProcessGroup::Options>(
      "nccl", std::chrono::milliseconds(1800 * 1000));
  pg = c10::make_intrusive<c10d::ProcessGroup>(store, rank, world_size, options);
#else
  c10d::TCPStoreOptions store_opts{};
  store_opts.port = static_cast<std::uint16_t>(master_port);
  store_opts.isServer = (rank == 0);
  store_opts.numWorkers = static_cast<std::size_t>(world_size);
  store_opts.useLibUV = false;
  store = c10::make_intrusive<c10d::TCPStore>(master_addr, store_opts);
  pg = c10::make_intrusive<c10d::ProcessGroup>(store, rank, world_size);
#endif
#if TE_FLUX_HAS_PG_NCCL
  auto nccl_backend = c10::make_intrusive<c10d::ProcessGroupNCCL>(store, rank, world_size);
  pg->setBackend(c10::DeviceType::CUDA, c10d::ProcessGroup::BackendType::NCCL, nccl_backend);
  NVTE_COMM_GEMM_FLUX_LOG("create_flux_process_group: ProcessGroupNCCL attached rank=%d world=%d\n",
                          rank, world_size);
#else
  NVTE_ERROR("ROCm comm+GEMM requires torch ProcessGroupNCCL support, "
             "but ProcessGroupNCCL header is unavailable in this PyTorch build.");
#endif
  cached = pg;
  flux_process_group_cache().owned = true;
  return pg;
}
#endif

}  // namespace

#ifdef USE_ROCM
namespace transformer_engine {
void nvte_comm_gemm_set_flux_process_group(c10::intrusive_ptr<c10d::ProcessGroup> pg) {
  NVTE_API_CALL(nvte_comm_gemm_set_flux_process_group);
  flux_process_group_cache() = {std::move(pg), false};
}
}  // namespace transformer_engine
#endif

struct NVTECommGemmCtx {
  int64_t nranks;
  int64_t rank;
  ncclComm_t comm;
#ifdef USE_ROCM
  NVTEFluxCommGemmCtx* flux_ctx = nullptr;
#endif
  CudaStream stream;
#ifndef USE_ROCM
  CudaEvent event;
  CublasMp cublas_mp;
  CublasMpGrid grid_col_major;
  CublasMpGrid grid_row_major;
  CublasMpMatrixDesc a_desc;
  CublasMpMatrixDesc b_desc;
  CublasMpMatrixDesc d_desc;
  CublasMpMatmulDesc matmul_desc;
  void* workspace;
  size_t workspace_size;
#endif
};

namespace {

int64_t block_size(NVTECommGemmCtx* ctx, int64_t global_size) {
  // Use non-cyclic layout to maximize opportunity for comm overlap.
  return (global_size + ctx->nranks - 1) / ctx->nranks;
}

#ifndef USE_ROCM
void AgGemmInitMatrices(NVTECommGemmCtx* ctx, int64_t* ldd, int64_t m, int64_t n, int64_t k,
                        const Tensor* a, const Tensor* b, const Tensor* d, bool transa,
                        bool transb) {
  const auto [a0, a1] = a->flat_2d_dims();
  const auto [b0, b1] = b->flat_2d_dims();
  const auto [d0, d1] = d->flat_2d_dims();

  if (transa) {
    NVTE_CHECK(a1 == k, "Unsupported tensor dimension in A: expected ", k, ", got ", a1);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(k, m, k, block_size(ctx, m), 0, 0, k,
                                                     get_cuda_dtype(a->dtype()),
                                                     ctx->grid_row_major.get(), ctx->a_desc.get()));
  } else {
    NVTE_CHECK(a0 == k, "Unsupported tensor dimension in A: expected ", k, ", got ", a0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(m, k, block_size(ctx, m), k, 0, 0,
                                                     block_size(ctx, m), get_cuda_dtype(a->dtype()),
                                                     ctx->grid_col_major.get(), ctx->a_desc.get()));
  }
  if (transb) {
    NVTE_CHECK(b0 == k, "Unsupported tensor dimensionin B: expected ", k, ", got ", b0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(n, k, block_size(ctx, n), k, 0, 0,
                                                     block_size(ctx, n), get_cuda_dtype(b->dtype()),
                                                     ctx->grid_col_major.get(), ctx->b_desc.get()));
  } else {
    NVTE_CHECK(b1 == k, "Unsupported tensor dimension in B: expected ", k, ", got ", b1);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(k, n, k, block_size(ctx, n), 0, 0, k,
                                                     get_cuda_dtype(b->dtype()),
                                                     ctx->grid_row_major.get(), ctx->b_desc.get()));
  }
  NVTE_CHECK(d0 == n, "Unsupported tensor dimension in D: expected ", n, ", got ", d0);
  *ldd = block_size(ctx, m);
  NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(m, n, block_size(ctx, m), block_size(ctx, n), 0,
                                                   0, *ldd, get_cuda_dtype(d->dtype()),
                                                   ctx->grid_col_major.get(), ctx->d_desc.get()));
}

void GemmRsInitMatrices(NVTECommGemmCtx* ctx, int64_t* ldd, int64_t m, int64_t n, int64_t k,
                        const Tensor* a, const Tensor* b, const Tensor* d, bool transa,
                        bool transb) {
  const auto [a0, a1] = a->flat_2d_dims();
  const auto [b0, b1] = b->flat_2d_dims();
  const auto [d0, d1] = d->flat_2d_dims();

  if (transa) {
    NVTE_CHECK(a0 == m, "Unsupported tensor dimension in A: expected ", m, ", got ", a0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(k, m, block_size(ctx, k), m, 0, 0,
                                                     block_size(ctx, k), get_cuda_dtype(a->dtype()),
                                                     ctx->grid_col_major.get(), ctx->a_desc.get()));
  } else {
    NVTE_CHECK(a1 == m, "Unsupported tensor dimension in A: expected ", m, ", got ", a1);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(m, k, m, block_size(ctx, k), 0, 0, m,
                                                     get_cuda_dtype(a->dtype()),
                                                     ctx->grid_row_major.get(), ctx->a_desc.get()));
  }
  // B is (K/P, N) local -- K is distributed across ranks, N is fully replicated.
  if (transb) {
    NVTE_CHECK(b1 == n, "Unsupported tensor dimension in B: expected ", n, ", got ", b1);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(n, k, block_size(ctx, n), block_size(ctx, k),
                                                     0, 0, n, get_cuda_dtype(b->dtype()),
                                                     ctx->grid_row_major.get(), ctx->b_desc.get()));
  } else {
    NVTE_CHECK(b0 == n, "Unsupported tensor dimension in B: expected ", n, ", got ", b0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(
        k, n, block_size(ctx, k), block_size(ctx, n), 0, 0, block_size(ctx, k),
        get_cuda_dtype(b->dtype()), ctx->grid_col_major.get(), ctx->b_desc.get()));
  }
  NVTE_CHECK(d1 == m, "Unsupported tensor dimension in D: expected ", m, ", got ", d1);
  *ldd = m;
  NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(m, n, m, block_size(ctx, n), 0, 0, *ldd,
                                                   get_cuda_dtype(d->dtype()),
                                                   ctx->grid_row_major.get(), ctx->d_desc.get()));

  const cudaDataType_t comm_type = get_cuda_dtype(d->dtype());
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
      ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_COMMUNICATION_TYPE, &comm_type,
      sizeof comm_type));
}

void GemmArInitMatrices(NVTECommGemmCtx* ctx, int64_t* ldd, int64_t m, int64_t n, int64_t k,
                        const Tensor* a, const Tensor* b, const Tensor* d, bool transa,
                        bool transb) {
  const auto [a0, a1] = a->flat_2d_dims();
  const auto [b0, b1] = b->flat_2d_dims();
  const auto [d0, d1] = d->flat_2d_dims();

  if (transa) {
    NVTE_CHECK(a0 == m, "Unsupported tensor dimension in A: expected ", m, ", got ", a0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(k, m, block_size(ctx, k), m, 0, 0,
                                                     block_size(ctx, k), get_cuda_dtype(a->dtype()),
                                                     ctx->grid_col_major.get(), ctx->a_desc.get()));
  } else {
    NVTE_ERROR("N transpose flag is not supported for input A");
  }
  if (transb) {
    NVTE_ERROR("T transpose flag is not supported for input B");
  } else {
    NVTE_CHECK(b0 == n, "Unsupported tensor dimension in B: expected ", n, ", got ", b0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(k, n, block_size(ctx, k), n, 0, 0,
                                                     block_size(ctx, k), get_cuda_dtype(b->dtype()),
                                                     ctx->grid_col_major.get(), ctx->b_desc.get()));
  }
  NVTE_CHECK(d1 == m, "Unsupported tensor dimension in D: expected ", m, ", got ", d1);
  *ldd = m;
  NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(m, n * ctx->nranks, m, n, 0, 0, *ldd,
                                                   get_cuda_dtype(d->dtype()),
                                                   ctx->grid_row_major.get(), ctx->d_desc.get()));

  const cublasMpMatmulEpilogue_t epilogue = CUBLASMP_MATMUL_EPILOGUE_ALLREDUCE;
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
      ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE, &epilogue,
      sizeof epilogue));
}

using InitMatricesFn = void (*)(NVTECommGemmCtx*, int64_t*, int64_t, int64_t, int64_t,
                                const Tensor*, const Tensor*, const Tensor*, bool, bool);

cublasMpMatmulAlgoType_t cublasmp_algo(NVTECommGemmAlgoType algo) {
  static const std::unordered_map<NVTECommGemmAlgoType, cublasMpMatmulAlgoType_t> s_map{
      {kNVTECommGemmAlgoDefault, CUBLASMP_MATMUL_ALGO_TYPE_DEFAULT},
      {kNVTECommGemmAlgoSplitP2P, CUBLASMP_MATMUL_ALGO_TYPE_SPLIT_P2P},
      {kNVTECommGemmAlgoSplitMulticast, CUBLASMP_MATMUL_ALGO_TYPE_SPLIT_MULTICAST},
      {kNVTECommGemmAlgoAtomicP2P, CUBLASMP_MATMUL_ALGO_TYPE_ATOMIC_P2P},
      {kNVTECommGemmAlgoAtomicMulticast, CUBLASMP_MATMUL_ALGO_TYPE_ATOMIC_MULTICAST},
  };
  auto it = s_map.find(algo);
  return it != s_map.end() ? it->second : static_cast<cublasMpMatmulAlgoType_t>(algo);
}

void cublasmp_gemm(InitMatricesFn init_matrices_fn, NVTECommGemmCtx* ctx, NVTECommGemmAlgoType algo,
                   int64_t m, int64_t n, int64_t k, const Tensor* a, const Tensor* b,
                   const Tensor* d, const Tensor* bias, const Tensor* pre_act_out, bool transa,
                   bool transb, bool grad, bool accumulate, int comm_sm_count,
                   cudaStream_t main_stream) {
  for (auto t : {a, b, d}) {
    NVTE_CHECK(is_tensor_scaling(t->scaling_mode),
               "Unsupported scaling mode: " + std::to_string(t->scaling_mode));
  }

  // Mirror cublaslt_gemm.cu's CanonicalizeGemmInput for FP8 tensor scaling: depending on the
  // architecture and the quantizer's usage modes, the appropriate data + scale_inv
  // may live on the rowwise or columnwise side of the tensor.
  //   * Hopper (!nvte_is_non_tn_fp8_gemm_supported): only TN FP8 GEMMs are supported, so an
  //     FP8 input not already in TN orientation must be swapped to its columnwise (transposed)
  //     view and the transpose flag flipped.
  //   * Blackwell+ (nvte_is_non_tn_fp8_gemm_supported): any FP8 GEMM layout is supported, but
  //     the quantizer usage may have only been set to columnwise. In that case, fall back to
  //     the columnwise view and flip the transpose flag so the GEMM sees the matching data and
  //     scale_inv pair.
  // The original tensor is never modified; a new Tensor view aliases the columnwise pointers.
  const bool fp8_needs_tn = !nvte_is_non_tn_fp8_gemm_supported();
  auto canonicalize_fp8_input = [fp8_needs_tn](const Tensor* t, bool current_trans, bool want_trans,
                                               const char* side) -> std::pair<Tensor, bool> {
    if (!is_fp8_dtype(t->dtype())) {
      return {*t, current_trans};
    }
    const bool hopper_tn_swap = fp8_needs_tn && current_trans != want_trans;
    const bool blackwell_missing_rowwise = !fp8_needs_tn && !t->has_data();
    if (!hopper_tn_swap && !blackwell_missing_rowwise) {
      return {*t, current_trans};
    }
    NVTE_CHECK(t->has_columnwise_data() && is_fp8_dtype(t->columnwise_data.dtype),
               "cuBLASMp FP8 GEMM input ", side, " is missing column-wise usage");
    Tensor view;
    view.scaling_mode = t->scaling_mode;
    view.data = t->columnwise_data;
    view.scale_inv = t->columnwise_scale_inv;
    // Columnwise data is the transposed view of the original — flip the transpose flag.
    return {view, !current_trans};
  };

  auto [a_used, transa_eff] = canonicalize_fp8_input(a, transa, /*want_trans=*/true, "A");
  auto [b_used, transb_eff] = canonicalize_fp8_input(b, transb, /*want_trans=*/false, "B");
  transa = transa_eff;
  transb = transb_eff;

  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorInit(ctx->matmul_desc.get(), CUBLAS_COMPUTE_32F));

  int64_t ldd{};
  init_matrices_fn(ctx, &ldd, m, n, k, &a_used, &b_used, d, transa, transb);

  const cublasOperation_t trans_a = transa ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t trans_b = transb ? CUBLAS_OP_T : CUBLAS_OP_N;
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
      ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_TRANSA, &trans_a,
      sizeof trans_a));
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
      ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_TRANSB, &trans_b,
      sizeof trans_b));
  cublasMpMatmulAlgoType_t algo_attr = cublasmp_algo(algo);
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
      ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_ALGO_TYPE, &algo_attr,
      sizeof algo_attr));

  const cublasMpMatmulMatrixScale_t scale_mode = CUBLASMP_MATMUL_MATRIX_SCALE_SCALAR_FP32;
  if (is_fp8_dtype(a_used.dtype())) {
    NVTE_CHECK(a_used.scale_inv.dptr, "Scaling must be set for FP8 dtype");
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_A_SCALE_MODE, &scale_mode,
        sizeof scale_mode));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_A_SCALE_POINTER,
        &a_used.scale_inv.dptr, sizeof(void*)));
  }
  if (is_fp8_dtype(b_used.dtype())) {
    NVTE_CHECK(b_used.scale_inv.dptr, "Scaling must be set for FP8 dtype");
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_B_SCALE_MODE, &scale_mode,
        sizeof scale_mode));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_B_SCALE_POINTER,
        &b_used.scale_inv.dptr, sizeof(void*)));
  }
  if (is_fp8_dtype(d->dtype())) {
    NVTE_CHECK(d->scale.dptr, "Scaling must be set for FP8 dtype");
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_D_SCALE_MODE, &scale_mode,
        sizeof scale_mode));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_D_SCALE_POINTER,
        &d->scale.dptr, sizeof(void*)));
    if (d->amax.dptr) {
      NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
          ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_AMAX_D_POINTER,
          &d->amax.dptr, sizeof(void*)));
    }
  }

  // Might be set to ALLREDUCE before, need to OR with the new flags to set.
  cublasMpMatmulEpilogue_t epilogue{};
  size_t size_read{};
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorGetAttribute(
      ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE, &epilogue,
      sizeof epilogue, &size_read));
  NVTE_CHECK(size_read == sizeof epilogue);
  // (bias, gelu, grad) -> epilogue
  const std::map<std::tuple<bool, bool, bool>, cublasMpMatmulEpilogue_t> flags_to_epilogue{
      {{true, true, false}, CUBLASMP_MATMUL_EPILOGUE_GELU_AUX_BIAS},
      {{true, true, true}, CUBLASMP_MATMUL_EPILOGUE_DGELU_BGRAD},
      {{true, false, false}, CUBLASMP_MATMUL_EPILOGUE_BIAS},
      {{true, false, true}, CUBLASMP_MATMUL_EPILOGUE_BGRADB},
      {{false, true, false}, CUBLASMP_MATMUL_EPILOGUE_GELU_AUX},
      {{false, true, true}, CUBLASMP_MATMUL_EPILOGUE_DGELU},
  };
  if (auto it =
          flags_to_epilogue.find({bias ? bias->data.dptr != nullptr : false,
                                  pre_act_out ? pre_act_out->data.dptr != nullptr : false, grad});
      it != flags_to_epilogue.end()) {
    epilogue = static_cast<cublasMpMatmulEpilogue_t>(epilogue | it->second);
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE, &epilogue,
        sizeof epilogue));
  }

  if (bias && bias->data.dptr) {
    cudaDataType_t bias_type = get_cuda_dtype(bias->data.dtype);
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_BIAS_DATA_TYPE, &bias_type,
        sizeof bias_type));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_BIAS_POINTER, &bias->data.dptr,
        sizeof bias->data.dptr));
  }

  if (pre_act_out && pre_act_out->data.dptr) {
    cudaDataType_t aux_type = get_cuda_dtype(pre_act_out->data.dtype);
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_DATA_TYPE,
        &aux_type, sizeof aux_type));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_POINTER,
        &pre_act_out->data.dptr, sizeof pre_act_out->data.dptr));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_LD, &ldd,
        sizeof ldd));
    if (is_fp8_dtype(pre_act_out->dtype())) {
      NVTE_CHECK(pre_act_out->scale.dptr, "Scaling must be set for FP8 dtype");
      NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
          ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_SCALE_MODE,
          &scale_mode, sizeof scale_mode));
      NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
          ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_SCALE_POINTER,
          &pre_act_out->scale.dptr, sizeof(void*)));
      if (pre_act_out->amax.dptr) {
        NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
            ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_AMAX_POINTER,
            &pre_act_out->amax.dptr, sizeof(void*)));
      }
    }
  }

  if (comm_sm_count) {
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_COMMUNICATION_SM_COUNT,
        &comm_sm_count, sizeof comm_sm_count));
  }

  NVTE_CHECK_CUBLASMP(cublasMpSetStream(ctx->cublas_mp.get(), main_stream));

  size_t wrksp_size_device{};
  size_t wrksp_size_host{};

  float alpha = 1.0;
  float beta = accumulate ? 1.0 : 0.0;
  std::tuple args{ctx->cublas_mp.get(),
                  ctx->matmul_desc.get(),
                  m,
                  n,
                  k,
                  &alpha,
                  a_used.data.dptr,
                  1,
                  1,
                  ctx->a_desc.get(),
                  b_used.data.dptr,
                  1,
                  1,
                  ctx->b_desc.get(),
                  &beta,
                  accumulate ? d->data.dptr : nullptr,
                  1,
                  1,
                  accumulate ? ctx->d_desc.get() : nullptr,
                  d->data.dptr,
                  1,
                  1,
                  ctx->d_desc.get()};
  NVTE_CHECK_CUBLASMP(
      std::apply(cublasMpMatmul_bufferSize,
                 std::tuple_cat(args, std::tuple{&wrksp_size_device, &wrksp_size_host})));

  std::vector<uint8_t> workspace_host(wrksp_size_host);
  if (ctx->workspace_size < wrksp_size_device) {
    if (ctx->workspace) {
      NVTE_CHECK_CUBLASMP(cublasMpBufferDeregister(ctx->grid_row_major.get(), ctx->workspace));
      NVTE_CHECK_CUBLASMP(cublasMpFree(ctx->grid_col_major.get(), ctx->workspace));
    }
    NVTE_CHECK_CUBLASMP(
        cublasMpMalloc(ctx->grid_col_major.get(), &ctx->workspace, wrksp_size_device));
    NVTE_CHECK_CUBLASMP(
        cublasMpBufferRegister(ctx->grid_row_major.get(), ctx->workspace, wrksp_size_device));
    ctx->workspace_size = wrksp_size_device;
  }

  NVTE_CHECK_CUBLASMP(
      std::apply(cublasMpMatmul,
                 std::tuple_cat(args, std::tuple{ctx->workspace, ctx->workspace_size,
                                                 workspace_host.data(), workspace_host.size()})));
}
#endif

}  // namespace

#ifdef USE_ROCM
NVTECommGemmCtx* nvte_comm_gemm_ctx_create(ncclComm_t comm, int nranks, int rank) {
  NVTE_API_CALL(nvte_comm_gemm_ctx_create);
  auto pg = create_flux_process_group(rank, nranks);
  auto* ctx = create_flux_overlap_ctx(pg.get(), nranks, rank);
  ctx->comm = comm;
  return ctx;
}

NVTECommGemmCtx* transformer_engine::create_flux_overlap_ctx(c10d::ProcessGroup* group,
                                                            int nranks, int rank) {
  NVTE_CHECK(group && group->getSize() == nranks && group->getRank() == rank,
             "Flux: TP group rank or size mismatch.");
  auto flux_pg = c10::intrusive_ptr<c10d::ProcessGroup>::reclaim_copy(group);
  ncclComm_t comm = nullptr;
#else
NVTECommGemmCtx* nvte_comm_gemm_ctx_create(ncclComm_t comm, int nranks, int rank) {
  NVTE_API_CALL(nvte_comm_gemm_ctx_create);
#endif
  auto stream = CudaStreamCreate();
#ifndef USE_ROCM
  auto event = CudaEventCreate(cudaEventDisableTiming);
  auto cublas_mp = CublasMpCreate(stream.get());

  auto col_major = CublasMpGridCreate(nranks, 1, CUBLASMP_GRID_LAYOUT_COL_MAJOR, comm);
  auto row_major = CublasMpGridCreate(1, nranks, CUBLASMP_GRID_LAYOUT_ROW_MAJOR, comm);

  // Pre-creating matrix descriptors here, will be initialized with the actual params later.
  auto a_desc = CublasMpMatrixDescCreate(1, 1, 1, 1, 0, 0, 1, CUDA_R_16F, row_major.get());
  auto b_desc = CublasMpMatrixDescCreate(1, 1, 1, 1, 0, 0, 1, CUDA_R_16F, row_major.get());
  auto d_desc = CublasMpMatrixDescCreate(1, 1, 1, 1, 0, 0, 1, CUDA_R_16F, row_major.get());

  auto matmul_desc = CublasMpMatmulDescCreate(CUBLAS_COMPUTE_32F);
#endif

#ifdef USE_ROCM
  // Flux IPC setup uses synchronous hipMemcpy around a Torch collective.
  // Its execution stream must participate in legacy default-stream ordering.
  auto* flux_ctx = nvte_flux_comm_gemm_ctx_create(std::move(flux_pg), /*nnodes=*/1, stream.get());
  NVTE_COMM_GEMM_FLUX_LOG("nvte_comm_gemm_ctx_create: flux_ctx=%p rank=%d nranks=%d",
                          static_cast<void*>(flux_ctx), rank, nranks);
#endif

  return new NVTECommGemmCtx{
      .nranks = nranks,
      .rank = rank,
      .comm = comm,
#ifdef USE_ROCM
      .flux_ctx = flux_ctx,
#endif
      .stream = std::move(stream),
#ifndef USE_ROCM
      .event = std::move(event),
      .cublas_mp = std::move(cublas_mp),
      .grid_col_major = std::move(col_major),
      .grid_row_major = std::move(row_major),
      .a_desc = std::move(a_desc),
      .b_desc = std::move(b_desc),
      .d_desc = std::move(d_desc),
      .matmul_desc = std::move(matmul_desc),
      .workspace = nullptr,
      .workspace_size = 0,
#endif
  };
}

void nvte_comm_gemm_ctx_destroy(NVTECommGemmCtx* ctx) {
  NVTE_API_CALL(nvte_comm_gemm_ctx_destroy);
#ifdef USE_ROCM
  nvte_flux_comm_gemm_ctx_destroy(ctx->flux_ctx);
#endif
#ifndef USE_ROCM
  if (ctx->workspace) {
    NVTE_CHECK_CUBLASMP(cublasMpBufferDeregister(ctx->grid_row_major.get(), ctx->workspace));
    NVTE_CHECK_CUBLASMP(cublasMpFree(ctx->grid_col_major.get(), ctx->workspace));
  }
#endif
  delete ctx;
}

#ifdef USE_ROCM
namespace {
bool use_mixed_fp8(NVTECommGemmCtx* ctx, NVTETensor a, NVTETensor b, bool transa, bool transb,
                   bool grad, bool accumulate) {
  if (!ctx || !ctx->comm || !transa || transb || grad || accumulate) return false;
  const auto a_type = convertNVTETensorCheck(a)->data.dtype;
  const auto b_type = convertNVTETensorCheck(b)->data.dtype;
  return a_type != b_type && is_fp8_dtype(a_type) && is_fp8_dtype(b_type);
}

// TE passes column-major weight A and activation B. Flux consumes row-major
// activation first, so swap both the operands and their inverse scales.
struct FluxOperands {
  const float* input_scale;
  const float* weight_scale;
  const float* output_scale;
  int quant_mode;
};

FluxOperands flux_operands(NVTETensor a, NVTETensor b, NVTETensor d) {
  const auto* weight = convertNVTETensorCheck(a);
  const auto* input = convertNVTETensorCheck(b);
  const auto* output = convertNVTETensorCheck(d);
  // Flux receives raw FP32 pointers. Validate TE metadata before discarding it.
  auto inverse_scale = [](const Tensor* t) -> const float* {
    if (!is_fp8_dtype(t->data.dtype)) return nullptr;
    NVTE_CHECK(t->scaling_mode == NVTE_DELAYED_TENSOR_SCALING && t->scale_inv.dptr &&
                   t->scale_inv.dtype == DType::kFloat32 && t->scale_inv.numel() == 1,
               "Flux adapter: expected one FP32 inverse scale per FP8 tensor.");
    return static_cast<const float*>(t->scale_inv.dptr);
  };
  NVTE_CHECK(!output->scale.dptr ||
                 (output->scale.dtype == DType::kFloat32 && output->scale.numel() == 1),
             "Flux adapter: expected a scalar FP32 output scale.");
  return {inverse_scale(input), inverse_scale(weight), static_cast<const float*>(output->scale.dptr),
          is_fp8_dtype(input->data.dtype) ? 1 /* PerTensor */ : 0};
}
}  // namespace
#endif

void nvte_all_gather_gemm(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k, const NVTETensor a,
                          const NVTETensor b, const NVTETensor d, const NVTETensor bias,
                          const NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                          bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                          NVTECommGemmAlgoType algo) {
  NVTE_API_CALL(nvte_all_gather_gemm);
#ifdef USE_ROCM
  if (use_mixed_fp8(ctx, a, b, transa, transb, grad, accumulate)) {
    NVTE_COMM_GEMM_FLUX_LOG("mixed FP8 AG: RCCL + TE GEMM rank=%d\n", ctx->rank);
    return mixed_fp8_comm_gemm(ctx->flux_ctx, ctx->comm, /*all_gather=*/true, m, n, k, a, b,
                               d, bias, pre_act_out, main_stream);
  }
  transformer_engine::dispatch_flux_ag(ctx, m, n, k, a, b, d, bias, pre_act_out, transa, transb,
                                       grad, accumulate, comm_sm_count, main_stream, nullptr);
#else
  cublasmp_gemm(AgGemmInitMatrices, ctx, algo, m, n, k, convertNVTETensorCheck(a),
                convertNVTETensorCheck(b), convertNVTETensorCheck(d), convertNVTETensorCheck(bias),
                convertNVTETensorCheck(pre_act_out), transa, transb, grad, accumulate,
                comm_sm_count, main_stream);
#endif
}

#ifdef USE_ROCM
void transformer_engine::dispatch_flux_ag(NVTECommGemmCtx *ctx, int64_t m, int64_t n, int64_t k,
                      NVTETensor a, NVTETensor b, NVTETensor d, NVTETensor bias,
                      NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                      bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                      NVTETensor gathered,
                      const std::function<void(const at::Tensor &)> &consume) {
  NVTE_CHECK(ctx && ctx->flux_ctx, "Flux: missing context.");
  NVTE_COMM_GEMM_FLUX_LOG(
      "nvte_all_gather_gemm: Flux path m=%lld n=%lld k=%lld transa=%d transb=%d grad=%d "
      "accumulate=%d comm_sm=%d",
      static_cast<long long>(m), static_cast<long long>(n), static_cast<long long>(k),
      static_cast<int>(transa), static_cast<int>(transb), static_cast<int>(grad),
      static_cast<int>(accumulate), comm_sm_count);
  const auto scales = flux_operands(a, b, d);
  nvte_flux_all_gather_gemm(ctx->flux_ctx, n, m, k, b, a, d, bias, pre_act_out,
                            /*transa=*/transb, /*transb=*/!transa,
                            grad, accumulate, comm_sm_count, main_stream, scales.input_scale,
                            scales.weight_scale, scales.output_scale, scales.quant_mode, gathered,
                            consume);
}

void transformer_engine::dispatch_flux_rs(
    NVTECommGemmCtx *ctx, int64_t m, int64_t n, int64_t k, NVTETensor a, NVTETensor b,
    NVTETensor d, NVTETensor bias, NVTETensor pre_act_out, bool transa, bool transb,
    bool grad, bool accumulate, int comm_sm_count, cudaStream_t main_stream,
    at::Tensor *owned_output) {
  NVTE_CHECK(ctx && ctx->flux_ctx, "Flux RS: missing context.");
  NVTE_COMM_GEMM_FLUX_LOG(
      "nvte_gemm_reduce_scatter: Flux path m=%lld n=%lld k=%lld transa=%d transb=%d grad=%d "
      "accumulate=%d comm_sm=%d",
      static_cast<long long>(m), static_cast<long long>(n), static_cast<long long>(k),
      static_cast<int>(transa), static_cast<int>(transb), static_cast<int>(grad),
      static_cast<int>(accumulate), comm_sm_count);
  const auto scales = flux_operands(a, b, d);
  nvte_flux_gemm_reduce_scatter(ctx->flux_ctx, n, m, k, b, a, d, bias, pre_act_out,
                                /*transa=*/transb, /*transb=*/!transa,
                                grad, accumulate, comm_sm_count, main_stream,
                                scales.input_scale, scales.weight_scale, scales.output_scale,
                                scales.quant_mode, owned_output);
}
#endif

void nvte_gemm_reduce_scatter(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                              const NVTETensor a, const NVTETensor b, const NVTETensor d,
                              const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                              bool transb, bool grad, bool accumulate, int comm_sm_count,
                              cudaStream_t main_stream, NVTECommGemmAlgoType algo) {
  NVTE_API_CALL(nvte_gemm_reduce_scatter);
#ifdef USE_ROCM
  if (use_mixed_fp8(ctx, a, b, transa, transb, grad, accumulate)) {
    NVTE_COMM_GEMM_FLUX_LOG("mixed FP8 RS: TE GEMM + RCCL FP16 rank=%d\n", ctx->rank);
    return mixed_fp8_comm_gemm(ctx->flux_ctx, ctx->comm, /*all_gather=*/false, m, n, k, a, b,
                               d, bias, pre_act_out, main_stream);
  }
  dispatch_flux_rs(ctx, m, n, k, a, b, d, bias, pre_act_out, transa, transb, grad,
                   accumulate, comm_sm_count, main_stream, nullptr);
#else
  cublasmp_gemm(GemmRsInitMatrices, ctx, algo, m, n, k, convertNVTETensorCheck(a),
                convertNVTETensorCheck(b), convertNVTETensorCheck(d), convertNVTETensorCheck(bias),
                convertNVTETensorCheck(pre_act_out), transa, transb, grad, accumulate,
                comm_sm_count, main_stream);
#endif
}

void nvte_gemm_all_reduce(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k, const NVTETensor a,
                          const NVTETensor b, const NVTETensor d, const NVTETensor bias,
                          const NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                          bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                          NVTECommGemmAlgoType algo) {
  NVTE_API_CALL(nvte_gemm_all_reduce);
#ifdef USE_ROCM
  NVTE_ERROR("Flux does not implement GEMM+AllReduce.");
#else
  cublasmp_gemm(GemmArInitMatrices, ctx, algo, m, n, k, convertNVTETensorCheck(a),
                convertNVTETensorCheck(b), convertNVTETensorCheck(d), convertNVTETensorCheck(bias),
                convertNVTETensorCheck(pre_act_out), transa, transb, grad, accumulate,
                comm_sm_count, main_stream);
#endif
}

int64_t nvte_comm_gemm_numroc(NVTECommGemmCtx* ctx, int64_t global_size) {
  NVTE_API_CALL(nvte_comm_gemm_numroc);
#ifndef USE_ROCM
  return cublasMpNumroc(global_size, block_size(ctx, global_size), ctx->rank, 0, ctx->nranks);
#else
  return block_size(ctx, global_size);
#endif
}

#else  // Neither cuBLASMp nor ROCm Flux

struct NVTECommGemmCtx {};

NVTECommGemmCtx* nvte_comm_gemm_ctx_create(ncclComm_t comm, int nranks, int rank) {
  NVTE_ERROR("Transformer Engine has not been built with cuBLASMp support.");
}

void nvte_comm_gemm_ctx_destroy(NVTECommGemmCtx* ctx) {
  NVTE_ERROR("Transformer Engine has not been built with cuBLASMp support.");
}

void nvte_all_gather_gemm(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k, const NVTETensor a,
                          const NVTETensor b, const NVTETensor d, const NVTETensor bias,
                          const NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                          bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                          NVTECommGemmAlgoType algo) {
  NVTE_ERROR("Transformer Engine has not been built with cuBLASMp support.");
}

void nvte_gemm_reduce_scatter(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                              const NVTETensor a, const NVTETensor b, const NVTETensor d,
                              const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                              bool transb, bool grad, bool accumulate, int comm_sm_count,
                              cudaStream_t main_stream, NVTECommGemmAlgoType algo) {
  NVTE_ERROR("Transformer Engine has not been built with cuBLASMp support.");
}

void nvte_gemm_all_reduce(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k, const NVTETensor a,
                          const NVTETensor b, const NVTETensor d, const NVTETensor bias,
                          const NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                          bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                          NVTECommGemmAlgoType algo) {
  NVTE_ERROR("Transformer Engine has not been built with cuBLASMp support.");
}

int64_t nvte_comm_gemm_numroc(NVTECommGemmCtx* ctx, int64_t global_size) {
  NVTE_ERROR("Transformer Engine has not been built with cuBLASMp support.");
}

#endif  // cuBLASMp or ROCm Flux

#ifdef USE_ROCM
void nvte_comm_gemm_finalize(void) {
#ifdef NVTE_WITH_CUBLASMP
  auto& cache = flux_process_group_cache();
  // A caller-supplied process group is shut down by its owner.
  if (cache.owned && cache.pg) cache.pg->shutdown();
  cache = {};
#endif
}
#endif
