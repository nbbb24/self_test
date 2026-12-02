#!/usr/bin/env bash
set -eo pipefail

work=${MF_TEST_WORK_DIR:?Set MF_TEST_WORK_DIR to the test work directory}
sdk=${MF_CANN_ROOT:-/usr/local/Ascend/cann}
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$sdk/set_env.sh"
export ASCEND_HOME_PATH="$sdk"
export PYTHON_HOME="${PYTHON_HOME:-$(python3 -c 'import sys; print(sys.prefix)')}"
export MF_BUILD_JOBS="${MF_BUILD_JOBS:-8}"
export IS_MANYLINUX="${IS_MANYLINUX:-FALSE}"
if [[ ${MF_TEST_SUPPRESS_CMAKE_REGENERATION:-0} == 1 ]]; then
    export CMAKE_TOOLCHAIN_FILE="$script_dir/build_settings.cmake"
fi

cd -- "$work/source"
bash script/build_and_pack_run.sh --build_mode RELEASE --xpu_type NPU --build_python ON
