# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

function test_fail() {
    RET=1
    FAILED_CASES="$FAILED_CASES $1"
    echo "Error: sub-test failed: $1"
}

RET=0
FAILED_CASES=""

# Find TE
: ${TE_PATH:=/opt/transformerengine}
: ${XML_LOG_DIR:=/logs}
mkdir -p "$XML_LOG_DIR"

cmake_args=()
run_ep=1
if [[ ( -d /opt/dtk || -n "${ROCM_PATH:-}" ) && ! -e /bin/nvcc ]]; then
    # The ROCm CMake project only defines test_comm_gemm (EP requires CUDA).
    set -eo pipefail
    count=$(python3 -c 'import torch; print(torch.cuda.device_count())')
    if (( count < 4 )); then
        echo "L1_cpp_distributed requires four visible DCUs, found $count" >&2
        exit 1
    fi
    if [[ -z "$TE_LIB_PATH" ]]; then
        TE_LIB_PATH=$(python3 -c 'from importlib.metadata import distribution
print(next(f.locate().parent for f in distribution("transformer-engine").files if f.name == "libtransformer_engine.so"))')
    fi
    export LD_LIBRARY_PATH="$TE_LIB_PATH:$LD_LIBRARY_PATH"
    # Re-resolve the library when switching wheels in the same build directory.
    cmake_args=(-UTE_LIB -DTE_LIB_PATH="$TE_LIB_PATH")
    run_ep=0
else
    TE_LIB_PATH=$(pip3 show transformer-engine | grep -E "Location:|Editable project location:" | tail -n 1 | awk '{print $NF}')
    export LD_LIBRARY_PATH=$TE_LIB_PATH:$LD_LIBRARY_PATH
    count=$(nvidia-smi --list-gpus | wc -l)
fi

if [[ $count -ge 4 ]]; then
    cd "$TE_PATH/tests/cpp_distributed"
    configure_ok=1
    cmake -GNinja -S. -Bbuild "${cmake_args[@]}" || { test_fail "configure"; configure_ok=0; }

    # Build each suite independently so one suite's build failure does not
    # mask the other's results. Skip mpirun when the binary is missing.
    if [[ $configure_ok -eq 1 ]]; then
        comm_gemm_ok=1
        ep_ok=$run_ep
        cmake --build build --target test_comm_gemm || { test_fail "test_comm_gemm_build"; comm_gemm_ok=0; }
        if [[ $run_ep -eq 1 ]]; then
            cmake --build build --target test_ep || { test_fail "test_ep_build"; ep_ok=0; }
        fi

        if [[ $comm_gemm_ok -eq 1 ]]; then
            # Per-rank XML to avoid a write race on a shared path.
            export XML_LOG_DIR
            mpirun --allow-run-as-root --np 4 --oversubscribe bash -c \
                'exec ./build/test_comm_gemm --gtest_output=xml:$XML_LOG_DIR/cpp_distributed_test_comm_gemm.rank${OMPI_COMM_WORLD_RANK}.xml' \
                || test_fail "test_comm_gemm"
        fi

        if [[ $ep_ok -eq 1 ]]; then
            # EP suites; runner self-skips on pre-Hopper GPUs.
            GTEST_XML_PREFIX="$XML_LOG_DIR/cpp_distributed_test_ep" \
                bash ./run_test_ep.sh 4 ./build || test_fail "test_ep"
        fi
    fi
fi

if [ "$RET" -ne 0 ]; then
    echo "FAILED sub-tests:$FAILED_CASES"
fi
exit $RET
