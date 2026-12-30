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

#ifdef USE_ROCM
#include <hip/hip_runtime_api.h>
#ifndef cudaStream_t
using cudaStream_t = hipStream_t;
#endif
#ifndef cudaSetDevice
#define cudaSetDevice hipSetDevice
#endif
#ifndef cudaMemcpy
#define cudaMemcpy hipMemcpy
#endif
#ifndef cudaMemcpyDefault
#define cudaMemcpyDefault hipMemcpyDefault
#endif
#ifndef cudaStreamCreate
#define cudaStreamCreate hipStreamCreate
#endif
#ifndef cudaStreamSynchronize
#define cudaStreamSynchronize hipStreamSynchronize
#endif
#ifndef cudaStreamDestroy
#define cudaStreamDestroy hipStreamDestroy
#endif
#ifndef cudaDeviceSynchronize
#define cudaDeviceSynchronize hipDeviceSynchronize
#endif
#else
#include <cuda.h>
#endif
#include <gtest/gtest.h>
#include <mpi.h>
#ifdef USE_ROCM
#include <rccl/rccl.h>
#include <transformer_engine/comm_gemm_hip.h>
#include <transformer_engine/gemm_hip.h>
#include <transformer_engine/transformer_engine_hip.h>
#else
#include <nccl.h>
#include <transformer_engine/comm_gemm.h>
#include <transformer_engine/gemm.h>
#include <transformer_engine/transformer_engine.h>
#include <cublasmp.h>
#endif

#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#ifdef USE_ROCM
#include "../cpp/test_common_hip.h"
#include "common_hip.h"
#else
#include "../cpp/test_common.h"
#include "common.h"
#endif

#include <cmath>

using transformer_engine::DType;
using transformer_engine::TypeInfo;

#define CHECK_MPI(expr)                                              \
  do {                                                               \
    int err = (expr);                                                \
    if (err != MPI_SUCCESS) {                                        \
      char err_str[MPI_MAX_ERROR_STRING + 1]{};                      \
      int _len{};                                                    \
      MPI_Error_string(err, err_str, &_len);                         \
      EXPECT_TRUE(false) << "MPI error: " << err << ": " << err_str; \
    }                                                                \
  } while (false)

#define CHECK_NCCL(expr)                                                              \
  do {                                                                                \
    ncclResult_t err = (expr);                                                        \
    if (err != ncclSuccess) {                                                         \
      EXPECT_TRUE(false) << "NCCL error: " << err << ": " << ncclGetErrorString(err); \
    }                                                                                 \
  } while (false)

#ifndef USE_ROCM
#define CHECK_CU(expr)                                          \
  do {                                                          \
    CUresult err = (expr);                                      \
    if (err != CUDA_SUCCESS) {                                  \
      const char* str{};                                        \
      CUresult e_str = cuGetErrorString(err, &str);             \
      if (e_str != CUDA_SUCCESS) str = "(unknown)";             \
      EXPECT_TRUE(false) << "CU error: " << err << ": " << str; \
    }                                                           \
  } while (false)
#endif

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  CHECK_MPI(MPI_Init(&argc, &argv));
  auto ret = RUN_ALL_TESTS();
#ifdef USE_ROCM
  nvte_comm_gemm_finalize();
#endif
  CHECK_MPI(MPI_Finalize());
  return ret;
}

#ifndef USE_ROCM
int GetDeviceComputeCapability(int device_id) {
  int major{};
  int minor{};
  CHECK_CU(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device_id));
  CHECK_CU(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device_id));
  return major * 10 + minor;
}
#endif

template <typename T>
bool IsDTypeSupported(int /* device_id */) {
  return true;
}

bool SupportsCommGemmFp8(int device_id) {
#ifdef USE_ROCM
  hipDeviceProp_t props{};
  NVTE_CHECK_CUDA(hipGetDeviceProperties(&props, device_id));
  const std::string arch(props.gcnArchName);
  return arch.substr(0, arch.find(':')) == "gfx938";
#else
  return GetDeviceComputeCapability(device_id) >= 89;
#endif
}

template <>
bool IsDTypeSupported<test::fp8e5m2>(int device_id) {
  return SupportsCommGemmFp8(device_id);
}

template <>
bool IsDTypeSupported<test::fp8e4m3>(int device_id) {
  return SupportsCommGemmFp8(device_id);
}

template <typename... Ts>
bool AllDTypesSupported(int device_id) {
  return (IsDTypeSupported<Ts>(device_id) && ...);
}

template <typename T>
std::vector<T> CopyMatrix(const std::vector<T>& data, size_t mstart, size_t nstart, size_t msize,
                          size_t nsize, size_t ld) {
  std::vector<T> ret(msize * nsize);
  size_t dst = 0;
  for (size_t j = nstart; j < nstart + nsize; ++j) {
    for (size_t i = mstart; i < mstart + msize; ++i) {
      ret[dst++] = data[j * ld + i];
    }
  }
  return ret;
}

template <typename T>
std::vector<float> CastToFloat(const std::vector<T>& in) {
  std::vector<float> out(in.size());
  for (size_t i = 0; i < in.size(); ++i) {
    out[i] = static_cast<float>(in[i]);
  }
  return out;
}

template <typename T>
ncclDataType_t NcclDataType();

template <>
ncclDataType_t NcclDataType<test::fp16>() {
  return ncclFloat16;
}

template <>
ncclDataType_t NcclDataType<test::bf16>() {
  return ncclBfloat16;
}

template <>
ncclDataType_t NcclDataType<test::fp32>() {
  return ncclFloat;
}

template <>
ncclDataType_t NcclDataType<test::fp8e4m3>() {
  return ncclFloat8e4m3;
}

template <>
ncclDataType_t NcclDataType<test::fp8e5m2>() {
  return ncclFloat8e5m2;
}



template <typename T>
std::vector<T> AllGatherColsSharded(const std::vector<T>& local, int64_t rows, int64_t local_cols,
                                    int64_t global_cols) {
  std::vector<int64_t> cols_per_rank{};
  int nranks{};
  CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks));
  cols_per_rank.resize(nranks);
  CHECK_MPI(MPI_Allgather(&local_cols, 1, MPI_INT64_T, cols_per_rank.data(), 1, MPI_INT64_T,
                          MPI_COMM_WORLD));

  std::vector<int> counts(nranks);
  std::vector<int> displs(nranks, 0);
  for (int r = 0; r < nranks; ++r) {
    counts[r] = static_cast<int>(cols_per_rank[r] * rows * sizeof(T));
    if (r > 0) displs[r] = displs[r - 1] + counts[r - 1];
  }

  std::vector<T> gathered(rows * global_cols);
  CHECK_MPI(MPI_Allgatherv(local.data(), static_cast<int>(local.size() * sizeof(T)), MPI_BYTE,
                           gathered.data(), counts.data(), displs.data(), MPI_BYTE,
                           MPI_COMM_WORLD));
  return gathered;
}

template <typename T>
std::vector<T> AllGatherRowsSharded(const std::vector<T>& local, int64_t local_rows, int64_t cols,
                                    int64_t global_rows) {
  std::vector<int64_t> rows_per_rank{};
  int nranks{};
  CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks));
  rows_per_rank.resize(nranks);
  CHECK_MPI(MPI_Allgather(&local_rows, 1, MPI_INT64_T, rows_per_rank.data(), 1, MPI_INT64_T,
                          MPI_COMM_WORLD));

  std::vector<int> counts(nranks);
  std::vector<int> displs(nranks, 0);
  for (int r = 0; r < nranks; ++r) {
    counts[r] = static_cast<int>(rows_per_rank[r] * sizeof(T));
    if (r > 0) displs[r] = displs[r - 1] + counts[r - 1];
  }

  std::vector<T> gathered(global_rows * cols);
  for (int64_t col = 0; col < cols; ++col) {
    const auto* send = reinterpret_cast<const uint8_t*>(local.data() + col * local_rows);
    auto* recv = reinterpret_cast<uint8_t*>(gathered.data() + col * global_rows);
    CHECK_MPI(MPI_Allgatherv(send, static_cast<int>(local_rows * sizeof(T)), MPI_BYTE, recv,
                             counts.data(), displs.data(), MPI_BYTE, MPI_COMM_WORLD));
  }
  return gathered;
}

template <typename T>
test::Tensor Make(size_t m, size_t n, float scale) {
  test::Tensor ret("", std::vector{n, m}, TypeInfo<T>::dtype);
  if (test::isFp8Type(TypeInfo<T>::dtype)) {
    ret.set_scale(scale);
    ret.set_scale_inv(1.0 / scale);
  }
  return ret;
}

template <typename T>
test::Tensor MakeFromData(const std::vector<T>& data, size_t mstart, size_t nstart, size_t msize,
                          size_t nsize, size_t ld, float scale) {
  test::Tensor ret("", std::vector{nsize, msize}, TypeInfo<T>::dtype);
  if (test::isFp8Type(TypeInfo<T>::dtype)) {
    ret.set_scale(scale);
    ret.set_scale_inv(1.0 / scale);
  }
  auto local = CopyMatrix(data, mstart, nstart, msize, nsize, ld);
  NVTE_CHECK_CUDA(cudaMemcpy(ret.rowwise_dptr(), local.data(), local.size() * sizeof local[0],
                             cudaMemcpyDefault));
  return ret;
}

template <typename T>
float GetScale(float amax) {
  if constexpr (sizeof(T) > 1) return 1.0;
  return static_cast<float>(static_cast<T>(std::numeric_limits<float>::max())) / amax;
}

struct Params {
  DType a_type;
  DType b_type;
  DType d_type;
  bool transa;
  bool transb;
  size_t m;
  size_t n;
  size_t k;
  float tol;
};

class CommGemmFixure : public ::testing::TestWithParam<Params> {
 protected:
  enum class OverlapType {
    kAllGather,
    kReduceScatter,
    kAllReduce,
  };

  CommGemmFixure() {
    CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks_));
    CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &rank_));
    NVTE_CHECK_CUDA(cudaSetDevice(rank_));
    ncclUniqueId id{};
    if (rank_ == 0) CHECK_NCCL(ncclGetUniqueId(&id));
    CHECK_MPI(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
    CHECK_NCCL(ncclCommInitRank(&comm_, nranks_, id, rank_));
    ctx_ = nvte_comm_gemm_ctx_create(comm_, nranks_, rank_);
  }
  ~CommGemmFixure() {
    nvte_comm_gemm_ctx_destroy(ctx_);
    ncclCommDestroy(comm_);
  }

  struct PatternDims {
    int64_t a_rows_start;
    int64_t a_rows_num;
    int64_t a_cols_start;
    int64_t a_cols_num;
    int64_t b_rows_start;
    int64_t b_rows_num;
    int64_t b_cols_start;
    int64_t b_cols_num;
    int64_t d_rows_start;
    int64_t d_rows_num;
    int64_t d_cols_start;
    int64_t d_cols_num;
  };

  virtual PatternDims DistributeTensors(int64_t m, int64_t n, int64_t k) = 0;

  virtual OverlapType overlap_type() const = 0;

  virtual void CommGemm(int64_t m, int64_t n, int64_t k, const NVTETensor a, const NVTETensor b,
                        const NVTETensor d, const NVTETensor bias, const NVTETensor pre_act_out,
                        bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                        cudaStream_t stream) = 0;

  template <typename AType, typename BType, typename DType, typename BiasType>
  void Run(bool transa, bool transb, size_t m, size_t n, size_t k, float tol) {
#ifdef USE_ROCM
    if constexpr ((std::is_same_v<AType, test::fp8e4m3> && std::is_same_v<BType, test::fp8e5m2>) ||
                  (std::is_same_v<AType, test::fp8e5m2> && std::is_same_v<BType, test::fp8e4m3>)) {
      GTEST_SKIP() << "AG/RS requires matching FP8 input formats on ROCm";
    }
#endif
    if (!AllDTypesSupported<AType, BType, DType, BiasType>(rank_))
      GTEST_SKIP() << "FP8 is not supported on device " << rank_;

    cudaStream_t stream{};
    NVTE_CHECK_CUDA(cudaStreamCreate(&stream));
#ifdef USE_ROCM
    const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)>
        stream_guard(stream, cudaStreamDestroy);
#endif

    constexpr float MAX_IN = 1.0;
    std::mt19937 rng(12);
#ifdef USE_ROCM
    // Long reductions with positive inputs saturate GELU. Signed, exactly
    // representable products exercise both branches and isolate the epilogue.
    std::uniform_int_distribution<int> signed_bits(-1, 1);
    auto dist = [&](auto& engine) { return signed_bits(engine) * 0.125f; };
#else
    std::uniform_real_distribution<float> dist(0.0, MAX_IN);
#endif

    float a_scale = GetScale<AType>(MAX_IN);
    float b_scale = GetScale<BType>(MAX_IN);
    float d_scale = GetScale<DType>(MAX_IN * MAX_IN * k);
    float bias_scale = GetScale<BiasType>(MAX_IN);

    std::vector<AType> adata(m * k);
    std::generate(adata.begin(), adata.end(),
                  [&rng, &dist, a_scale] { return static_cast<AType>(dist(rng) * a_scale); });
    std::vector<BType> bdata(k * n);
    std::generate(bdata.begin(), bdata.end(),
                  [&rng, &dist, b_scale] { return static_cast<BType>(dist(rng) * b_scale); });
    std::vector<BiasType> biasdata(m);
#ifdef USE_ROCM
    std::uniform_real_distribution<float> bias_dist(-1.0f, 1.0f);
    std::generate(biasdata.begin(), biasdata.end(), [&] {
      return static_cast<BiasType>(bias_dist(rng) * bias_scale);
    });
#else
    std::generate(biasdata.begin(), biasdata.end(), [&rng, &dist, bias_scale] {
      return static_cast<BiasType>(dist(rng) * bias_scale);
    });

#endif
    auto dims = DistributeTensors(m, n, k);
    auto a = transa ? MakeFromData<AType>(adata, dims.a_rows_start, dims.a_cols_start,
                                          dims.a_rows_num, dims.a_cols_num, k, a_scale)
                    : MakeFromData<AType>(adata, dims.a_cols_start, dims.a_rows_start,
                                          dims.a_cols_num, dims.a_rows_num, m, a_scale);
    auto b = transb ? MakeFromData<BType>(bdata, dims.b_cols_start, dims.b_rows_start,
                                          dims.b_cols_num, dims.b_rows_num, n, b_scale)
                    : MakeFromData<BType>(bdata, dims.b_rows_start, dims.b_cols_start,
                                          dims.b_rows_num, dims.b_cols_num, k, b_scale);
    auto bias = MakeFromData<BiasType>(biasdata, dims.d_rows_start, 0, dims.d_rows_num, 1, m,
                                       bias_scale);
    auto d = Make<DType>(dims.d_rows_num, dims.d_cols_num, d_scale);
    auto aux = Make<DType>(dims.d_rows_num, dims.d_cols_num, d_scale);
    transformer_engine::TensorWrapper empty_bias(nullptr, std::vector<size_t>{0},
                                                 TypeInfo<BiasType>::dtype);
#ifdef USE_ROCM
    transformer_engine::TensorWrapper empty_aux(nullptr, std::vector<size_t>{0},
                                                TypeInfo<DType>::dtype);
#endif

    bool grad = false;
    bool accumulate = false;
    CommGemm(m, n, k, a.data(), b.data(), d.data(), bias.data(), aux.data(), transa, transb, grad,
             accumulate, 0 /*comm_sm_count*/, stream);
#ifdef USE_ROCM
    // Keep the independent RCCL reference from starting while peers still run Flux.
    NVTE_CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_MPI(MPI_Barrier(MPI_COMM_WORLD));
#endif
    auto workspace = Make<uint8_t>(1, 32 << 20, 1.0);

    std::vector<float> out_golden{};
#ifdef USE_ROCM
    std::vector<float> aux_golden;
    auto apply_reference_epilogue = [&](std::vector<float>& values) {
      aux_golden.reserve(values.size());
      for (size_t i = 0; i < values.size(); ++i) {
        const auto feature = dims.d_rows_start + i % dims.d_rows_num;
        // The collective writes the output dtype before TE applies bias in FP32.
        const float x = static_cast<float>(static_cast<DType>(values[i])) +
                        static_cast<float>(biasdata[feature]);
        aux_golden.push_back(static_cast<float>(static_cast<DType>(x)));
        const float activated =
            x * (0.5f + 0.5f * std::tanh(x * (0.79788456f + 0.03567741f * x * x)));
        values[i] = static_cast<float>(static_cast<DType>(activated));
      }
    };
#endif
    if (overlap_type() == OverlapType::kAllGather) {
      // Build AG reference input by explicitly all-gathering the sharded input operand.
      std::vector<BType> b_global_data{};
      if (transb) {
        auto b_local = CopyMatrix(bdata, dims.b_cols_start, dims.b_rows_start, dims.b_cols_num,
                                  dims.b_rows_num, n);
        b_global_data = AllGatherRowsSharded(b_local, dims.b_cols_num, k, n);
      } else {
        auto b_local = CopyMatrix(bdata, dims.b_rows_start, dims.b_cols_start, dims.b_rows_num,
                                  dims.b_cols_num, k);
        b_global_data = AllGatherColsSharded(b_local, k, dims.b_cols_num, n);
      }

      auto b_ref =
          transb ? MakeFromData<BType>(b_global_data, 0, 0, n, k, n, b_scale)
                 : MakeFromData<BType>(b_global_data, 0, 0, k, n, k, b_scale);
#ifdef USE_ROCM
      // Check the public output writeback contract using an independent FP32 GEMM and epilogue.
      auto d_ref = Make<float>(dims.d_rows_num, dims.d_cols_num, 1.0f);
      nvte_cublas_gemm(a.data(), b_ref.data(), d_ref.data(), empty_bias.data(), empty_aux.data(),
                       transa, transb, grad, workspace.data(), accumulate,
                       true /* use_split_accumulator */, 0 /* math_sm_count */, stream);
      out_golden.resize(dims.d_rows_num * dims.d_cols_num);
      NVTE_CHECK_CUDA(cudaStreamSynchronize(stream));
      NVTE_CHECK_CUDA(cudaMemcpy(out_golden.data(), d_ref.rowwise_dptr(),
                                 out_golden.size() * sizeof(float), cudaMemcpyDefault));
      apply_reference_epilogue(out_golden);
#else
      auto d_ref = Make<DType>(dims.d_rows_num, dims.d_cols_num, d_scale);
      auto aux_ref = Make<DType>(dims.d_rows_num, dims.d_cols_num, d_scale);
      nvte_cublas_gemm(a.data(), b_ref.data(), d_ref.data(), bias.data(), aux_ref.data(), transa,
                       transb, grad, workspace.data(), accumulate,
                       true /* use_split_accumulator */, 0 /* math_sm_count */, stream);

      std::vector<DType> out_ref(dims.d_rows_num * dims.d_cols_num);
      NVTE_CHECK_CUDA(cudaStreamSynchronize(stream));
      NVTE_CHECK_CUDA(cudaMemcpy(out_ref.data(), d_ref.rowwise_dptr(),
                                 out_ref.size() * sizeof(out_ref[0]), cudaMemcpyDefault));
      out_golden = CastToFloat(out_ref);
#endif
    } else {
      auto d_partial = Make<DType>(m, n, d_scale);
#ifdef USE_ROCM
      // The forward epilogue is applied to the reduced GEMM, once per output element.
      const auto aux_partial_tensor = empty_aux.data();
#else
      auto aux_partial = Make<DType>(m, n, d_scale);
      const auto aux_partial_tensor = aux_partial.data();
#endif
      nvte_cublas_gemm(a.data(), b.data(), d_partial.data(), empty_bias.data(),
                       aux_partial_tensor, transa, transb, grad, workspace.data(), accumulate,
                       true /* use_split_accumulator */, 0 /* math_sm_count */, stream);

      std::vector<DType> partial_host(m * n);
      NVTE_CHECK_CUDA(cudaStreamSynchronize(stream));
      NVTE_CHECK_CUDA(cudaMemcpy(partial_host.data(), d_partial.rowwise_dptr(),
                                 partial_host.size() * sizeof(partial_host[0]),
                                 cudaMemcpyDefault));
      std::vector<float> partial_float = CastToFloat(partial_host);

      auto d_partial_float = Make<float>(m, n, 1.0f);
      NVTE_CHECK_CUDA(cudaMemcpy(d_partial_float.rowwise_dptr(), partial_float.data(),
                                 partial_float.size() * sizeof(float), cudaMemcpyDefault));

      std::vector<float> reduced;
      if (overlap_type() == OverlapType::kReduceScatter) {
        auto d_reduced_float = Make<float>(dims.d_rows_num, dims.d_cols_num, 1.0f);
        CHECK_NCCL(ncclReduceScatter(d_partial_float.rowwise_dptr(), d_reduced_float.rowwise_dptr(),
                                     dims.d_rows_num * dims.d_cols_num, ncclFloat, ncclSum,
                                     comm_, stream));

        reduced.resize(dims.d_rows_num * dims.d_cols_num);
        NVTE_CHECK_CUDA(cudaStreamSynchronize(stream));
        NVTE_CHECK_CUDA(cudaMemcpy(reduced.data(), d_reduced_float.rowwise_dptr(),
                                   reduced.size() * sizeof(float), cudaMemcpyDefault));
      } else {
        CHECK_NCCL(ncclAllReduce(d_partial_float.rowwise_dptr(), d_partial_float.rowwise_dptr(),
                                 m * n, ncclFloat, ncclSum, comm_, stream));

        reduced.resize(m * n);
        NVTE_CHECK_CUDA(cudaStreamSynchronize(stream));
        NVTE_CHECK_CUDA(cudaMemcpy(reduced.data(), d_partial_float.rowwise_dptr(),
                                   reduced.size() * sizeof(float), cudaMemcpyDefault));
      }

#ifdef USE_ROCM
      apply_reference_epilogue(reduced);
      // The four-way BF16 sum rounds after each addition. Keep the FP32
      // collective as the independent D reference; check the preactivation
      // against the rounded sum before adding bias once.
      if constexpr (std::is_same_v<DType, test::bf16>) {
        if (nranks_ == 4 && overlap_type() == OverlapType::kReduceScatter) {
          const size_t count = reduced.size();
          ASSERT_EQ(partial_host.size(), count * nranks_);
          ASSERT_LE(count * sizeof(DType), std::numeric_limits<int>::max());
          const int bytes = static_cast<int>(count * sizeof(DType));
          CHECK_MPI(MPI_Alltoall(MPI_IN_PLACE, 0, MPI_BYTE, partial_host.data(), bytes,
                                 MPI_BYTE, MPI_COMM_WORLD));
          for (size_t i = 0; i < count; ++i) {
            float sum = static_cast<float>(partial_host[i]);
            for (int r = 1; r < nranks_; ++r) {
              sum = static_cast<float>(static_cast<DType>(
                  sum + static_cast<float>(partial_host[r * count + i])));
            }
            aux_golden[i] = static_cast<float>(
                static_cast<DType>(sum + static_cast<float>(biasdata[i % m])));
          }
        }
      }
#else
      for (size_t col = 0; col < dims.d_cols_num; ++col) {
        for (size_t row = 0; row < m; ++row) {
          reduced[col * m + row] += static_cast<float>(biasdata[row]);
        }
      }
#endif
      out_golden = std::move(reduced);
    }

    NVTE_CHECK_CUDA(cudaStreamSynchronize(stream));
#ifndef USE_ROCM
    NVTE_CHECK_CUDA(cudaStreamDestroy(stream));
#endif
    std::vector<DType> out(dims.d_rows_num * dims.d_cols_num);
    NVTE_CHECK_CUDA(
        cudaMemcpy(out.data(), d.rowwise_dptr(), out.size() * sizeof out[0], cudaMemcpyDefault));
    NVTE_CHECK(out.size() == out_golden.size());
    for (size_t i = 0; i < out.size(); ++i) {
#ifdef USE_ROCM
      ASSERT_NEAR(static_cast<float>(out[i]), out_golden[i], tol) << "D element " << i;
#else
      EXPECT_NEAR(static_cast<float>(out[i]), out_golden[i], tol);
#endif
    }
#ifdef USE_ROCM
    ASSERT_EQ(aux_golden.size(), out.size());
    NVTE_CHECK_CUDA(cudaMemcpy(out.data(), aux.rowwise_dptr(), out.size() * sizeof(out[0]),
                               cudaMemcpyDefault));
    for (size_t i = 0; i < out.size(); ++i) {
      // The legacy RS tolerance can hide a missing bias. Check the preactivation
      // separately, before any differences in the GELU approximation.
      ASSERT_NEAR(static_cast<float>(out[i]), aux_golden[i], 1e-3f) << "GELU aux element " << i;
    }
#endif
  }

  NVTECommGemmCtx* ctx_{};
  int nranks_{};
  int rank_{};
  ncclComm_t comm_{};
};

struct AgGemm : public CommGemmFixure {
  OverlapType overlap_type() const override { return OverlapType::kAllGather; }

  PatternDims DistributeTensors(int64_t m, int64_t n, int64_t k) override {
    auto a_cols_num = nvte_comm_gemm_numroc(ctx_, m);
    auto b_cols_num = nvte_comm_gemm_numroc(ctx_, n);

    int64_t a_cols_start{};
    int64_t b_cols_start{};
    MPI_Exscan(&a_cols_num, &a_cols_start, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Exscan(&b_cols_num, &b_cols_start, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);

    return PatternDims{
        .a_rows_start = 0,
        .a_rows_num = k,
        .a_cols_start = a_cols_start,
        .a_cols_num = a_cols_num,
        .b_rows_start = 0,
        .b_rows_num = k,
        .b_cols_start = b_cols_start,
        .b_cols_num = b_cols_num,
        .d_rows_start = a_cols_start,
        .d_rows_num = a_cols_num,
        .d_cols_start = 0,
        .d_cols_num = n,
    };
  }

  void CommGemm(int64_t m, int64_t n, int64_t k, const NVTETensor a, const NVTETensor b,
                const NVTETensor d, const NVTETensor bias, const NVTETensor pre_act_out,
                bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                cudaStream_t stream) override {
    nvte_all_gather_gemm(ctx_, m, n, k, a, b, d, bias, pre_act_out, transa, transb, grad,
                         accumulate, comm_sm_count, stream, kNVTECommGemmAlgoDefault);
  }
};

struct GemmRs : public CommGemmFixure {
  OverlapType overlap_type() const override { return OverlapType::kReduceScatter; }

  PatternDims DistributeTensors(int64_t m, int64_t n, int64_t k) override {
    auto rows_num = nvte_comm_gemm_numroc(ctx_, k);
    auto d_cols_num = nvte_comm_gemm_numroc(ctx_, n);

    int64_t rows_start{};
    int64_t d_cols_start{};
    MPI_Exscan(&rows_num, &rows_start, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Exscan(&d_cols_num, &d_cols_start, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);

    return PatternDims{
        .a_rows_start = rows_start,
        .a_rows_num = rows_num,
        .a_cols_start = 0,
        .a_cols_num = m,
        .b_rows_start = rows_start,
        .b_rows_num = rows_num,
        .b_cols_start = 0,
        .b_cols_num = n,
        .d_rows_start = 0,
        .d_rows_num = m,
        .d_cols_start = d_cols_start,
        .d_cols_num = d_cols_num,
    };
  }

  void CommGemm(int64_t m, int64_t n, int64_t k, const NVTETensor a, const NVTETensor b,
                const NVTETensor d, const NVTETensor bias, const NVTETensor pre_act_out,
                bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                cudaStream_t stream) override {
    nvte_gemm_reduce_scatter(ctx_, m, n, k, a, b, d, bias, pre_act_out, transa, transb, grad,
                             accumulate, comm_sm_count, stream, kNVTECommGemmAlgoDefault);
  }
};

#if defined(USE_ROCM) || CUBLASMP_VERSION >= 900
struct GemmAr : public CommGemmFixure {
  OverlapType overlap_type() const override { return OverlapType::kAllReduce; }

  PatternDims DistributeTensors(int64_t m, int64_t n, int64_t k) override {
    auto rows_num = nvte_comm_gemm_numroc(ctx_, k);

    int64_t rows_start{};
    MPI_Exscan(&rows_num, &rows_start, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);

    return PatternDims{
        .a_rows_start = rows_start,
        .a_rows_num = rows_num,
        .a_cols_start = 0,
        .a_cols_num = m,
        .b_rows_start = rows_start,
        .b_rows_num = rows_num,
        .b_cols_start = 0,
        .b_cols_num = n,
        .d_rows_start = 0,
        .d_rows_num = m,
        .d_cols_start = 0,
        .d_cols_num = n,
    };
  }

  void CommGemm(int64_t m, int64_t n, int64_t k, const NVTETensor a, const NVTETensor b,
                const NVTETensor d, const NVTETensor bias, const NVTETensor pre_act_out,
                bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                cudaStream_t stream) override {
    nvte_gemm_all_reduce(ctx_, m, n, k, a, b, d, bias, pre_act_out, transa, transb, grad,
                         accumulate, comm_sm_count, stream, kNVTECommGemmAlgoDefault);
  }
};
#endif

TEST_P(AgGemm, Gemm) {
  auto [a_type, b_type, d_type, transa, transb, m, n, k, tol] = GetParam();
  TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
      a_type, AType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
          b_type, BType,
          TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
              d_type, DType, Run<AType, BType, DType, DType>(transa, transb, m, n, k, tol);)));
}

TEST_P(GemmRs, Gemm) {
  auto [a_type, b_type, d_type, transa, transb, m, n, k, tol] = GetParam();
  TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
      a_type, AType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
          b_type, BType,
          TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
              d_type, DType, Run<AType, BType, DType, DType>(transa, transb, m, n, k, tol);)));
}

#if defined(USE_ROCM) || CUBLASMP_VERSION >= 900
TEST_P(GemmAr, Gemm) {
#ifdef USE_ROCM
  GTEST_SKIP() << "AG/RS validation excludes GEMM + AllReduce";
#else
  auto [a_type, b_type, d_type, transa, transb, m, n, k, tol] = GetParam();
  TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
      a_type, AType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
          b_type, BType,
          TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
              d_type, DType, Run<AType, BType, DType, DType>(transa, transb, m, n, k, tol);)));
#endif
}
#endif

std::string ParamSuffix(const testing::TestParamInfo<Params>& info) {
  const auto [a_type, b_type, d_type, transa, transb, m, n, k, _tol] = info.param;
  std::ostringstream ss;
  ss << static_cast<int>(a_type) << "_" << static_cast<int>(b_type) << "_"
     << static_cast<int>(d_type) << "_" << (transa ? "T" : "N") << (transb ? "T" : "N") << "_" << m
     << "x" << n << "x" << k;
  return ss.str();
}

#ifdef USE_ROCM
// Qwen3-8B TP2: the API takes global (features, tokens, reduction).
// AG shards features, RS shards reduction. NT adds a transposed activation
// check at an existing NN shape. FP16 reuses the BF16 training dimensions.
std::vector<Params> TrainingCases(bool ag) {
  std::vector<Params> cases;
  for (auto dtype : {DType::kFloat16, DType::kBFloat16}) {
    const float tol = ag ? 1e-3f : (dtype == DType::kFloat16 ? 7e-2f : 6e-1f);
    auto add = [&](bool ta, bool tb, size_t local) {
      cases.push_back({dtype, dtype, dtype, ta, tb, ag ? 2 * local : 4096, 4096,
                       ag ? 4096 : 2 * local, tol});
    };
    add(true, false, ag ? 3072 : 2048);    // QKV / PROJ forward
    add(true, false, ag ? 12288 : 6144);   // FC1 / FC2 forward
    add(false, false, ag ? 2048 : 3072);   // PROJ / QKV dgrad
    add(false, false, ag ? 6144 : 12288);  // FC2 / FC1 dgrad
    add(false, true, ag ? 2048 : 3072);
  }
  for (auto a : {DType::kFloat8E4M3, DType::kFloat8E5M2}) {
    for (auto b : {DType::kFloat8E4M3, DType::kFloat8E5M2}) {
      if (a == DType::kFloat8E5M2 && b == a) continue;
      cases.push_back({a, b, DType::kFloat16, true, false, ag ? 6144u : 4096u, 4096,
                       4096, ag ? 1e-3f : (a == b ? 1e-1f : 7e-2f)});
    }
  }
  return cases;
}
INSTANTIATE_TEST_SUITE_P(AgGemm, AgGemm, testing::ValuesIn(TrainingCases(true)), &ParamSuffix);
INSTANTIATE_TEST_SUITE_P(GemmRs, GemmRs, testing::ValuesIn(TrainingCases(false)), &ParamSuffix);
#else
INSTANTIATE_TEST_SUITE_P(AgGemm, AgGemm,
                         testing::Values(Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                                false, false, 256, 128, 64, 1e-3},
                                         Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                                false, true, 256, 128, 64, 1e-3},
                                         Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                                true, false, 256, 128, 64, 1e-3},
                                         Params{DType::kBFloat16, DType::kBFloat16,
                                                DType::kBFloat16, false, false, 256, 128, 64, 1e-3},
                                         Params{DType::kBFloat16, DType::kBFloat16,
                                                DType::kBFloat16, false, true, 256, 128, 64, 1e-3},
                                         Params{DType::kBFloat16, DType::kBFloat16,
                                                DType::kBFloat16, true, false, 256, 128, 64, 1e-3},
                                         Params{DType::kFloat8E4M3, DType::kFloat8E4M3,
                                                DType::kFloat16, true, false, 256, 128, 64, 1e-3},
                                         Params{DType::kFloat8E4M3, DType::kFloat8E5M2,
                                                DType::kFloat16, true, false, 256, 128, 64, 1e-3},
                                         Params{DType::kFloat8E5M2, DType::kFloat8E4M3,
                                                DType::kFloat16, true, false, 256, 128, 64, 1e-3}),
                         &ParamSuffix);

INSTANTIATE_TEST_SUITE_P(GemmRs, GemmRs,
                         testing::Values(Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                                false, false, 64, 128, 256, 7e-2},
                                         Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                                false, true, 64, 128, 256, 7e-2},
                                         Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                                true, false, 64, 128, 256, 7e-2},
                                         Params{DType::kBFloat16, DType::kBFloat16,
                                                DType::kBFloat16, false, false, 64, 128, 256, 6e-1},
                                         Params{DType::kBFloat16, DType::kBFloat16,
                                                DType::kBFloat16, false, true, 64, 128, 256, 6e-1},
                                         Params{DType::kBFloat16, DType::kBFloat16,
                                                DType::kBFloat16, true, false, 64, 128, 256, 6e-1},
                                         Params{DType::kFloat8E4M3, DType::kFloat8E4M3,
                                                DType::kFloat16, true, false, 64, 128, 256, 1e-1},
                                         Params{DType::kFloat8E4M3, DType::kFloat8E5M2,
                                                DType::kFloat16, true, false, 64, 128, 256, 7e-2},
                                         Params{DType::kFloat8E5M2, DType::kFloat8E4M3,
                                                DType::kFloat16, true, false, 64, 128, 256, 7e-2}),
                         &ParamSuffix);
#endif

#if defined(USE_ROCM) || CUBLASMP_VERSION >= 900
INSTANTIATE_TEST_SUITE_P(
    GemmAr, GemmAr,
    testing::Values(Params{DType::kFloat16, DType::kFloat16, DType::kFloat16, true, false, 64,
                           64 * 4, 64 * 4, 7e-2},
                    Params{DType::kBFloat16, DType::kBFloat16, DType::kBFloat16, true, false, 64,
                           64 * 4, 64 * 4, 6e-1},
                    Params{DType::kFloat8E5M2, DType::kFloat8E4M3, DType::kFloat16, true, false,
                           128, 128 * 4, 128 * 4, 1.5e-1},
                    Params{DType::kFloat8E4M3, DType::kFloat8E5M2, DType::kFloat16, true, false,
                           128, 128 * 4, 128 * 4, 1.5e-1},
                    Params{DType::kFloat8E4M3, DType::kFloat8E4M3, DType::kFloat16, true, false,
                           128, 128 * 4, 128 * 4, 1.5e-1}),
    &ParamSuffix);
#endif
