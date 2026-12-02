#!/usr/bin/env bash
set -eo pipefail

work=${MF_TEST_WORK_DIR:?Set MF_TEST_WORK_DIR to the test work directory}
sdk=${MF_CANN_ROOT:-/usr/local/Ascend/cann}
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$sdk/set_env.sh"
unset ASCEND_RT_VISIBLE_DEVICES
export ASCEND_HOME_PATH="$work/ascend_private"
test -r "$ASCEND_HOME_PATH/opp/vendors/cust/op_impl/aicpu/hybm/config/libcann_hybm_kernel.json"
test -r "$work/python/memfabric_hybrid/__init__.py"
export PYTHONPATH="$work/python"
export LD_LIBRARY_PATH="$work/python/memfabric_hybrid/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MF_HYBM_RDMA_SWAP_SPACE_SIZE="${MF_HYBM_RDMA_SWAP_SPACE_SIZE:-64}"
export MF_HYBM_URMA_SWAP_SPACE_SIZE="${MF_HYBM_URMA_SWAP_SPACE_SIZE:-64}"
export MF_HYBM_ENABLE_4K_PAGE="${MF_HYBM_ENABLE_4K_PAGE:-1}"
ulimit -c 0
exec python3 -B -u "$script_dir/tests/bm_copy_check.py" "$@"
