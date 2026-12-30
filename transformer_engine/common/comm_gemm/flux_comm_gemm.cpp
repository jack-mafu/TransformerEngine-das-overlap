/*************************************************************************
 * Copyright (c) 2026, ByteDance Ltd. & Advanced Micro Devices, Inc.
 * Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * 
 * Modified by Hygon Information Technology Co., Ltd., 2026.
 *
 * Flux comm+GEMM implementation (ROCm / HIP), aligned with:
 * - flux-develop-dtk/test/cpp_test/ag_test/main.cpp
 * - flux-develop-dtk/test/cpp_test/rs_test/main.cpp
 *
 * Internal detail only; TE callers include transformer_engine/flux_comm_gemm.h.
 ************************************************************************/

#include <transformer_engine/flux_comm_gemm.h>
#include <transformer_engine/gemm.h>

#include "../common.h"
#include "../util/cuda_runtime.h"
#include "../util/logging.h"

#include <cuda_runtime_api.h>

#include <ATen/ATen.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#if __has_include(<interface/ag_gemm_interface.h>)
#include <interface/ag_gemm_interface.h>
#include <interface/gemm_rs_interface.h>
#elif __has_include(<ag_gemm_interface.h>)
#include <ag_gemm_interface.h>
#include <gemm_rs_interface.h>
#else
#error "Flux C++ headers not found (expected interface/ag_gemm_interface.h or ag_gemm_interface.h)."
#endif

#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <type_traits>
#include <tuple>
#include <vector>

namespace transformer_engine {

namespace {

c10::ScalarType te_dtype_to_torch_scalar(DType dt) {
  switch (dt) {
    case DType::kFloat16:
      return c10::ScalarType::Half;
    case DType::kBFloat16:
      return c10::ScalarType::BFloat16;
    case DType::kFloat32:
      return c10::ScalarType::Float;
    case DType::kFloat8E4M3:
      return c10::ScalarType::Float8_e4m3fn;
    case DType::kFloat8E5M2:
      return c10::ScalarType::Float8_e5m2;
    default:
      NVTE_ERROR("Flux backend: unsupported dtype for rowwise buffer.");
  }
}

int resolve_ptr_device(const void *ptr) {
  int dev = cuda::current_device();
  cudaPointerAttributes attr{};
  cudaError_t attr_err = cudaPointerGetAttributes(&attr, ptr);
  if (attr_err == cudaSuccess) {
#if CUDART_VERSION >= 10000
    if (attr.type == cudaMemoryTypeDevice) {
      dev = attr.device;
    }
#else
    if (attr.memoryType == cudaMemoryTypeDevice) {
      dev = attr.device;
    }
#endif
  } else {
    (void)cudaGetLastError();
  }
  return dev;
}

torch::Tensor rowwise_nvte_to_torch(const Tensor *t) {
  NVTE_CHECK(t != nullptr && t->has_data(), "Flux: invalid or empty tensor.");
  const auto &st = t->data;
  NVTE_CHECK(st.shape.size() >= 2, "Flux path expects tensors with at least 2 dimensions.");
  const int dev = resolve_ptr_device(st.dptr);
  return torch::from_blob(
      st.dptr,
      {static_cast<int64_t>(t->flat_first_dim()), static_cast<int64_t>(t->flat_last_dim())},
      torch::TensorOptions().dtype(te_dtype_to_torch_scalar(st.dtype)).device(at::kCUDA, dev));
}

// Matches flux/test/test_ag_kernel_fp8.py: PerTensor=1, PerChannel=2.
constexpr int kFluxQuantPerChannel = 2;

bytedance::flux::FluxQuantMode to_flux_quant_mode(int quant_mode) {
  NVTE_CHECK(
      quant_mode == static_cast<int>(bytedance::flux::FluxQuantMode::UnQuant) ||
          quant_mode == static_cast<int>(bytedance::flux::FluxQuantMode::PerTensor) ||
          quant_mode == static_cast<int>(bytedance::flux::FluxQuantMode::PerChannel),
      "Flux: unsupported quant_mode.");
  return static_cast<bytedance::flux::FluxQuantMode>(quant_mode);
}

c10::optional<torch::Tensor> optional_fp32_scale(const float *scale_ptr,
                                                const std::vector<int64_t> &shape) {
  if (scale_ptr == nullptr) {
    return c10::nullopt;
  }
  const int dev = resolve_ptr_device(scale_ptr);
  return torch::from_blob(
      const_cast<float *>(scale_ptr), shape,
      torch::TensorOptions().dtype(torch::kFloat32).device(at::kCUDA, dev));
}

// gfx938 Flux FP8 kernels store FP16 bits. RS must also reduce in FP16;
// passing BF16 here would reinterpret the partial results before reduction.
c10::ScalarType flux_output_dtype(const Tensor *input, const Tensor *output) {
  if (!is_fp8_dtype(input->data.dtype)) return te_dtype_to_torch_scalar(output->data.dtype);
  NVTE_CHECK(output->data.dtype == DType::kFloat16 || output->data.dtype == DType::kBFloat16,
             "Flux FP8 AG/RS requires FP16 or BF16 output.");
  return at::kHalf;
}

// Flux only accepts an empty bias. Run the forward epilogue on the same
// execution stream, after the collective and before handing back the result.
struct ForwardEpilogue {
  Tensor *bias;
  Tensor *aux;

  ForwardEpilogue(Tensor *b, Tensor *a, const Tensor *out, bool grad, bool accumulate)
      : bias(b && b->has_data() ? b : nullptr), aux(a && a->has_data() ? a : nullptr) {
    NVTE_CHECK(!accumulate, "Flux AG/RS: accumulate not implemented.");
    if (!bias && !aux) return;
    NVTE_CHECK(!grad, "Flux AG/RS: backward epilogue not implemented.");
    const auto dtype = out->data.dtype;
    NVTE_CHECK(dtype == DType::kFloat16 || dtype == DType::kBFloat16,
               "Flux forward epilogue requires FP16 or BF16 output.");
    if (bias) {
      NVTE_CHECK(bias->data.dtype == dtype && bias->numel() == out->flat_last_dim(),
                 "Expected one bias value per local output feature, matching output dtype.");
    }
    if (aux) {
      NVTE_CHECK(aux->data.dtype == dtype && aux->data.shape == out->data.shape &&
                     aux->data.dptr != out->data.dptr,
                 "GELU auxiliary output must be a distinct tensor matching the output.");
    }
  }

  void apply(torch::Tensor &output) const {
    if (!bias && !aux) return;
    auto values = output.to(at::kFloat);
    if (bias) {
      auto row = torch::from_blob(bias->data.dptr, {output.size(1)}, output.options());
      values.add_(row);
    }
    if (aux) {
      rowwise_nvte_to_torch(aux).copy_(values);
      at::gelu_(values, "tanh");
    }
    output.copy_(values);
  }
};

}  // namespace

struct NVTEFluxCommGemmCtx {
  c10::intrusive_ptr<c10d::ProcessGroup> process_group;
  int32_t nnodes = 1;
  int world_size = 1;
  c10::DeviceIndex device;
  cudaStream_t stream;  // Default stream or the enclosing context's owned stream.
  bool bound = false;
  using Event = std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(&cudaEventDestroy)>;
  struct Events {
    Event input_ready;
    Event output_ready;
    bool output_recorded = false;
  };
  struct CachedAG {
    std::unique_ptr<bytedance::flux::AGGemm> operation;
    bool needs_drain = false;
  };
  std::list<Events> submissions;
  std::mutex submission_mutex;
  using OperatorKey = std::tuple<int64_t, int64_t, int64_t, int, int, int, int>;
  std::map<OperatorKey, CachedAG> ag_operators;
  std::map<OperatorKey, std::unique_ptr<bytedance::flux::GemmRS>> rs_operators;
};

namespace {

NVTEFluxCommGemmCtx::Event make_flux_event() {
  cudaEvent_t event = nullptr;
  NVTE_CHECK_CUDA(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  return {event, cudaEventDestroy};
}

NVTEFluxCommGemmCtx::Events &get_submission_events(NVTEFluxCommGemmCtx &ctx) {
  // HIP leaves re-recording a pending event undefined. Reuse the oldest pair only after
  // its output marker (and therefore its input marker) has completed.
  auto &submissions = ctx.submissions;
  if (!submissions.empty() && submissions.front().output_recorded) {
    const auto status = cudaEventQuery(submissions.front().output_ready.get());
    if (status == cudaSuccess) {
      submissions.splice(submissions.end(), submissions, submissions.begin());
      submissions.back().output_recorded = false;
      return submissions.back();
    }
    if (status != cudaErrorNotReady) {
      NVTE_CHECK_CUDA(status);
    }
  }
  submissions.push_back({make_flux_event(), make_flux_event(), false});
  return submissions.back();
}

template <typename Submit>
void submit_flux(NVTEFluxCommGemmCtx &ctx, cudaStream_t caller_stream, Submit submit,
                 bool require_same_stream = false) {
  // Flux captures the Torch current stream at construction and keeps using it
  // on reuse. Submit construction and forward under the same stream guard.
  std::lock_guard<std::mutex> lock(ctx.submission_mutex);
  // Only borrow the default stream: external streams may die before the cache.
  if (!ctx.bound) {
    if (caller_stream == nullptr) ctx.stream = nullptr;
    ctx.bound = true;
  }
  // A fused consumer must use the caller's workspace on its original stream.
  // Decline before launching any part of the collective, under the binding lock.
  if (require_same_stream && caller_stream != ctx.stream) return;
  if (caller_stream == ctx.stream &&
      c10::cuda::getCurrentCUDAStream(ctx.device).stream() == caller_stream) {
    submit();
    return;
  }
  const c10::cuda::CUDAStreamGuard guard(ctx.stream
      ? c10::cuda::getStreamFromExternal(ctx.stream, ctx.device)
      : c10::cuda::getDefaultCUDAStream(ctx.device));
  if (caller_stream == ctx.stream) {
    submit();
    return;
  }
  auto &events = get_submission_events(ctx);
  NVTE_CHECK_CUDA(cudaEventRecord(events.input_ready.get(), caller_stream));
  NVTE_CHECK_CUDA(cudaStreamWaitEvent(ctx.stream, events.input_ready.get(), 0));

  try {
    submit();
  } catch (...) {
    // Preserve ordering for any work submitted before the exception.
    if (cudaEventRecord(events.output_ready.get(), ctx.stream) == cudaSuccess) {
      events.output_recorded = true;
      (void)cudaStreamWaitEvent(caller_stream, events.output_ready.get(), 0);
    }
    throw;
  }
  NVTE_CHECK_CUDA(cudaEventRecord(events.output_ready.get(), ctx.stream));
  events.output_recorded = true;
  NVTE_CHECK_CUDA(cudaStreamWaitEvent(caller_stream, events.output_ready.get(), 0));
}

}  // namespace

NVTEFluxCommGemmCtx *nvte_flux_comm_gemm_ctx_create(
    c10::intrusive_ptr<c10d::ProcessGroup> process_group, int32_t nnodes, cudaStream_t stream) {
  NVTE_API_CALL(nvte_flux_comm_gemm_ctx_create);
  NVTE_CHECK(process_group != nullptr, "Flux: process_group is null.");
  auto ctx = std::make_unique<NVTEFluxCommGemmCtx>();
  ctx->process_group = std::move(process_group);
  ctx->nnodes = nnodes;
  ctx->world_size = ctx->process_group->getSize();
  NVTE_CHECK(ctx->world_size > 0, "Flux: invalid world_size.");
  ctx->device = static_cast<c10::DeviceIndex>(cuda::current_device());
  ctx->stream = stream;
  return ctx.release();
}

void nvte_flux_comm_gemm_ctx_destroy(NVTEFluxCommGemmCtx *ctx) {
  NVTE_API_CALL(nvte_flux_comm_gemm_ctx_destroy);
  const c10::cuda::CUDAStreamGuard guard(ctx->stream
      ? c10::cuda::getStreamFromExternal(ctx->stream, ctx->device)
      : c10::cuda::getDefaultCUDAStream(ctx->device));
  // Cached operators own IPC buffers used by in-flight GPU work.
  NVTE_CHECK_CUDA(cudaStreamSynchronize(ctx->stream));
  delete ctx;
}

// 为让 test_comm_gemm.cu 的混合 FP8 用例通过，在 Flux 原生支持前用 TE GEMM 和 RCCL 兜底。
void mixed_fp8_comm_gemm(NVTEFluxCommGemmCtx *ctx, ncclComm_t comm, bool all_gather,
                         int64_t m, int64_t n, int64_t k, NVTETensor a, NVTETensor b,
                         NVTETensor d, NVTETensor bias, NVTETensor pre_act_out,
                         cudaStream_t main_stream) {
  const auto *weight = convertNVTETensorCheck(a);
  const auto *input = convertNVTETensorCheck(b);
  auto *output = convertNVTETensorCheck(d);
  int size, rank;
  NVTE_CHECK_NCCL(ncclCommCount(comm, &size));
  NVTE_CHECK_NCCL(ncclCommUserRank(comm, &rank));
  NVTE_CHECK(size == ctx->world_size && rank == ctx->process_group->getRank(),
             "Mixed FP8: communicator rank or size mismatch.");
  NVTE_CHECK(m > 0 && n > 0 && k > 0 && n % size == 0 && (all_gather ? m : k) % size == 0,
             "Mixed FP8: invalid global or sharded dimensions.");
  const size_t features = all_gather ? m / size : m;
  const size_t reduction = all_gather ? k : k / size;
  const size_t tokens = n / size;
  NVTE_CHECK(weight->data.dptr && input->data.dptr && output->data.dptr &&
                 weight->data.shape == std::vector<size_t>({features, reduction}) &&
                 input->data.shape == std::vector<size_t>({all_gather ? tokens : size_t(n), reduction}) &&
                 output->data.shape == std::vector<size_t>({all_gather ? size_t(n) : tokens, features}) &&
                 output->data.dtype == DType::kFloat16,
             "Mixed FP8: expected TN shards and FP16 output.");
  for (const auto *t : {weight, input}) {
    NVTE_CHECK(t->scaling_mode == NVTE_DELAYED_TENSOR_SCALING && t->scale_inv.dptr &&
                   t->scale_inv.numel() == 1 && t->scale_inv.dtype == DType::kFloat32,
               "Mixed FP8: expected one FP32 inverse scale per operand.");
  }
  const ForwardEpilogue epilogue(convertNVTETensor(bias), convertNVTETensor(pre_act_out),
                                  output, /*grad=*/false, /*accumulate=*/false);
  submit_flux(*ctx, main_stream, [&] {
    auto dst = rowwise_nvte_to_torch(output);
    const auto bytes = dst.options().dtype(at::kByte);
    constexpr size_t workspace_bytes = 32 << 20;
    auto storage = at::empty({workspace_bytes}, bytes);
    TensorWrapper workspace(storage.data_ptr(), std::vector<size_t>{workspace_bytes}, DType::kByte);
    TensorWrapper empty(nullptr, std::vector<size_t>{0}, DType::kFloat16);
    auto gemm = [&](NVTETensor activation, NVTETensor result) {
      nvte_cublas_gemm(a, activation, result, empty.data(), empty.data(), /*transa=*/true,
                       /*transb=*/false, /*grad=*/false, workspace.data(), /*accumulate=*/false,
                       /*use_split_accumulator=*/true, /*math_sm_count=*/0, ctx->stream);
    };
    if (all_gather) {
      // Gather raw FP8 bytes and their scales in rank order. Each B shard
      // can have a different scale, so apply it to just that shard's GEMM.
      auto gathered = at::empty({n, k}, bytes);
      auto scales = at::empty({size}, dst.options().dtype(at::kFloat));
      NVTE_CHECK_NCCL(ncclAllGather(input->data.dptr, gathered.data_ptr(), input->numel(),
                                    ncclUint8, comm, ctx->stream));
      NVTE_CHECK_NCCL(ncclAllGather(input->scale_inv.dptr, scales.data_ptr(), 1, ncclFloat,
                                    comm, ctx->stream));
      for (int peer = 0; peer < size; ++peer) {
        TensorWrapper shard(gathered.data_ptr<uint8_t>() + peer * input->numel(),
                            std::vector<size_t>{tokens, reduction}, input->data.dtype,
                            nullptr, nullptr, scales.data_ptr<float>() + peer);
        TensorWrapper result(dst.data_ptr<at::Half>() + peer * tokens * features,
                             std::vector<size_t>{tokens, features}, DType::kFloat16);
        gemm(shard.data(), result.data());
      }
    } else {
      // HIP Userbuffers reduces two-byte values as BF16. Keep the GEMM
      // partials in FP16 and explicitly request an FP16 sum from RCCL.
      auto partial = at::empty({n, m}, dst.options());
      TensorWrapper result(partial.data_ptr(), std::vector<size_t>{size_t(n), features},
                           DType::kFloat16);
      gemm(b, result.data());
      NVTE_CHECK_NCCL(ncclReduceScatter(partial.data_ptr(), dst.data_ptr(), output->numel(),
                                        ncclFloat16, ncclSum, comm, ctx->stream));
    }
    epilogue.apply(dst);
  });
}

void nvte_flux_all_gather_gemm(NVTEFluxCommGemmCtx *ctx, int64_t m, int64_t n, int64_t k,
                               const NVTETensor a, const NVTETensor b, const NVTETensor d,
                               const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                               bool transb, bool grad, bool accumulate, int /*comm_sm_count*/,
                               cudaStream_t main_stream, const float *input_scale,
                               const float *weight_scale, const float *output_scale,
                               int quant_mode, NVTETensor gathered,
                               const std::function<void(const at::Tensor &)> &consume) {
  NVTE_API_CALL(nvte_flux_all_gather_gemm);
  NVTE_CHECK(ctx != nullptr, "Flux: null context.");


  NVTE_CHECK(m % ctx->world_size == 0 && n % ctx->world_size == 0,
             "Flux AG: m and n must divide world_size (matching cpp_test partitioning).");

  Tensor *at = convertNVTETensorCheck(a);
  Tensor *bt = convertNVTETensorCheck(b);
  Tensor *dt = convertNVTETensorCheck(d);
  const ForwardEpilogue epilogue(convertNVTETensor(bias), convertNVTETensor(pre_act_out),
                                  dt, grad, accumulate);

  const int64_t m_rank = m / ctx->world_size;
  const int64_t n_rank = n / ctx->world_size;
  NVTE_CHECK(at->flat_first_dim() == static_cast<size_t>(transa ? k : m_rank) &&
                 at->flat_last_dim() == static_cast<size_t>(transa ? m_rank : k),
             "Flux AG: expected a shape (m/world_size, k).");
  if (transb) {
    // transpose_weight=true → Flux reads B as [K, N_rank] row-major
    NVTE_CHECK(bt->flat_first_dim() == static_cast<size_t>(k) &&
                   bt->flat_last_dim() == static_cast<size_t>(n_rank),
               "Flux AG: expected b shape (k, n/world_size) when transb=true.");
  } else {
    NVTE_CHECK(bt->flat_first_dim() == static_cast<size_t>(n_rank) &&
                   bt->flat_last_dim() == static_cast<size_t>(k),
               "Flux AG: expected b shape (n/world_size, k) when transb=false.");
  }
  NVTE_CHECK(dt->flat_first_dim() == static_cast<size_t>(m) &&
                 dt->flat_last_dim() == static_cast<size_t>(n_rank),
             "Flux AG: expected d shape (m, n/world_size).");

  const c10::ScalarType in_st = te_dtype_to_torch_scalar(at->data.dtype);
  const c10::ScalarType out_st = flux_output_dtype(at, dt);

  // Keep IPC buffers and signals alive across calls with the same shape.
  const NVTEFluxCommGemmCtx::OperatorKey key{
      m, n_rank, k, static_cast<int>(in_st), static_cast<int>(out_st),
      static_cast<int>(transb), quant_mode};
  submit_flux(*ctx, main_stream, [&] {
    auto &ag_gemm = ctx->ag_operators[key];
    if (!ag_gemm.operation) {
      ag_gemm.operation = std::make_unique<bytedance::flux::AGGemm>(
          ctx->process_group, ctx->nnodes, static_cast<int32_t>(m), static_cast<int32_t>(n_rank),
          static_cast<int32_t>(k), in_st, out_st,
          /*transpose_weight=*/transb,
          false, bytedance::flux::AGGemm::AGRingMode::All2All, false,
          to_flux_quant_mode(quant_mode));
    } else if (ag_gemm.needs_drain) {
      // A previous forward threw before it could finish the stream handoff.
      NVTE_CHECK_CUDA(cudaStreamSynchronize(ctx->stream));
    }

    auto input_t = rowwise_nvte_to_torch(at);
    if (transa) input_t = input_t.transpose(0, 1).contiguous();
    auto weight_t = rowwise_nvte_to_torch(bt);
    auto output_t = rowwise_nvte_to_torch(dt);
    const bool cast_output = output_t.scalar_type() != out_st;
    auto flux_out = cast_output ? torch::empty_like(output_t, output_t.options().dtype(out_st))
                                : output_t;
    const bool per_channel = quant_mode == kFluxQuantPerChannel;
    auto input_scale_opt = optional_fp32_scale(input_scale, {per_channel ? m_rank : 1, 1});
    auto weight_scale_opt = optional_fp32_scale(weight_scale, {1, per_channel ? n_rank : 1});
    auto output_scale_opt = optional_fp32_scale(output_scale, {1, 1});

    // Reuse is ordered by the captured stream through Flux's reset_signals().
    // This relies on the tested DTK runtime's handling of in-flight event
    // re-records inside Flux. Revalidate when changing runtime versions.
    ag_gemm.needs_drain = true;
    ag_gemm.operation->forward(input_t, weight_t, c10::nullopt, input_scale_opt, weight_scale_opt,
                               output_scale_opt, false, flux_out);
    if (cast_output) output_t.copy_(flux_out);
    if (consume) {
      // Submit the read under submission_mutex, before the next local copy and
      // the ready event preceding Flux's peer barrier on the same stream.
      const auto src = ag_gemm.operation->gather_input();
      NVTE_CHECK(src.scalar_type() == in_st && src.is_contiguous() && src.numel() == m * k,
                 "Flux AG: invalid gathered input for wgrad.");
      consume(src.view({m, k}));
    } else if (gathered != nullptr) {
      // Preserve the IPC buffer contents even if wgrad is deferred.
      auto dst = rowwise_nvte_to_torch(convertNVTETensorCheck(gathered));
      auto src = ag_gemm.operation->gather_input();
      NVTE_CHECK(dst.scalar_type() == src.scalar_type() && dst.numel() == m * k &&
                     src.numel() == dst.numel(), "Flux AG: invalid gathered input buffer.");
      dst.copy_(src.view_as(dst));
    }
    ag_gemm.needs_drain = false;
    epilogue.apply(output_t);
  }, /*require_same_stream=*/static_cast<bool>(consume));
}

void nvte_flux_gemm_reduce_scatter(NVTEFluxCommGemmCtx *ctx, int64_t m, int64_t n, int64_t k,
                                    const NVTETensor a, const NVTETensor b, const NVTETensor d,
                                    const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                                    bool transb, bool grad, bool accumulate, int /*comm_sm_count*/,
                                    cudaStream_t main_stream, const float *input_scale,
                                    const float *weight_scale, const float *output_scale,
                                    int quant_mode, at::Tensor *owned_output) {
  NVTE_API_CALL(nvte_flux_gemm_reduce_scatter);
  NVTE_CHECK(ctx != nullptr, "Flux: null context.");

  NVTE_CHECK(k % ctx->world_size == 0,
             "Flux RS: k must divide world_size (matching cpp_test partitioning).");

  Tensor *at = convertNVTETensorCheck(a);
  Tensor *bt = convertNVTETensorCheck(b);
  Tensor *dt = convertNVTETensorCheck(d);
  const ForwardEpilogue epilogue(convertNVTETensor(bias), convertNVTETensor(pre_act_out),
                                  dt, grad, accumulate);

  const int64_t k_rank = k / ctx->world_size;
  const int64_t m_rank = m / ctx->world_size;
  NVTE_CHECK(at->flat_first_dim() == static_cast<size_t>(transa ? k_rank : m) &&
                 at->flat_last_dim() == static_cast<size_t>(transa ? m : k_rank),
             "Flux RS: expected a shape (", m, ", ", k_rank, "), got (",
             at->flat_first_dim(), ", ", at->flat_last_dim(), "), ndim=",
             at->data.shape.size(), ", flat=(", at->flat_first_dim(), ", ",
             at->flat_last_dim(), ").");
  if (transb) {
    // transpose_weight=true → Flux reads B as [K_rank, N] row-major
    NVTE_CHECK(bt->flat_first_dim() == static_cast<size_t>(k_rank) &&
                   bt->flat_last_dim() == static_cast<size_t>(n),
               "Flux RS: expected b shape (k/world_size, n) when transb=true.");
  } else {
    NVTE_CHECK(bt->flat_first_dim() == static_cast<size_t>(n) &&
                   bt->flat_last_dim() == static_cast<size_t>(k_rank),
               "Flux RS: expected b shape (n, k/world_size) when transb=false.");
  }
  NVTE_CHECK(m % ctx->world_size == 0,
             "Flux RS: m must divide world_size for reduce-scatter.");
  NVTE_CHECK(dt->flat_first_dim() == static_cast<size_t>(m_rank) &&
                 dt->flat_last_dim() == static_cast<size_t>(n),
             "Flux RS: expected d shape (", m_rank, ", ", n, "), got (",
             dt->flat_first_dim(), ", ", dt->flat_last_dim(), ").");

  const c10::ScalarType in_st = te_dtype_to_torch_scalar(at->data.dtype);
  const c10::ScalarType out_st = flux_output_dtype(at, dt);

  // Keep IPC buffers and signals alive across calls with the same shape.
  const NVTEFluxCommGemmCtx::OperatorKey key{
      m, n, k, static_cast<int>(in_st), static_cast<int>(out_st),
      static_cast<int>(transb), quant_mode};
  submit_flux(*ctx, main_stream, [&] {
    auto &gemm_rs = ctx->rs_operators[key];
    if (!gemm_rs) {
      gemm_rs = std::make_unique<bytedance::flux::GemmRS>(
          ctx->process_group, ctx->nnodes, static_cast<int32_t>(m), static_cast<int32_t>(n), in_st,
          out_st,
          /*transpose_weight=*/transb,
          false, to_flux_quant_mode(quant_mode));
    }

    auto input_t = rowwise_nvte_to_torch(at);
    if (transa) input_t = input_t.transpose(0, 1).contiguous();
    auto weight_t = rowwise_nvte_to_torch(bt);
    const bool per_channel = quant_mode == kFluxQuantPerChannel;
    auto input_scale_opt = optional_fp32_scale(input_scale, {per_channel ? m : 1, 1});
    auto weight_scale_opt = optional_fp32_scale(weight_scale, {1, per_channel ? n : 1});
    auto output_scale_opt = optional_fp32_scale(output_scale, {1, 1});

    torch::Tensor ret =
        gemm_rs->forward(input_t, weight_t, c10::nullopt, input_scale_opt, weight_scale_opt,
                         output_scale_opt, false);

    NVTE_CHECK(ret.is_cuda() && ret.get_device() == ctx->device && ret.scalar_type() == out_st,
               "Flux RS: unexpected result device or dtype.");
    NVTE_CHECK(ret.dim() == 2 && ret.size(0) == m_rank && ret.size(1) == n,
               "Flux RS: unexpected result shape.");
    const auto requested = te_dtype_to_torch_scalar(dt->data.dtype);
    if (ret.scalar_type() != requested && owned_output == nullptr) {
      auto dst = rowwise_nvte_to_torch(dt);
      dst.copy_(ret);
      epilogue.apply(dst);
      return;
    }
    if (ret.scalar_type() != requested) ret = ret.to(requested);
    if (!ret.is_contiguous()) ret = ret.contiguous();
    epilogue.apply(ret);

    if (owned_output != nullptr) {
      // GemmRS allocates the final reduction separately from its reusable IPC buffers.
      *owned_output = std::move(ret);
      return;
    }
    NVTE_CHECK(dt->data.dptr != nullptr, "Flux RS: output tensor has no data.");
    NVTE_CHECK_CUDA(cudaMemcpyAsync(dt->data.dptr, ret.data_ptr(), ret.nbytes(),
                                   cudaMemcpyDeviceToDevice, ctx->stream));
  });
}

}  // namespace transformer_engine
