#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: MF_TEST_WORK_DIR=/absolute/work bash $0 IMAGE DEVICE [DEVICE ...]" >&2
    exit 2
fi
image=$1
shift
work=${MF_TEST_WORK_DIR:?Set MF_TEST_WORK_DIR to an absolute test work directory}
container=${MF_TEST_CONTAINER:-mf-sxy}
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
mkdir -p -- "$work"
work=$(cd -- "$work" && pwd -P)
runtime="$work/runtime/$(hostname -s)"
mkdir -p "$runtime"/{home,tmp,cache,plog,mf_logs}

if docker container inspect "$container" >/dev/null 2>&1; then
    echo "ERROR container already exists: $container" >&2
    exit 1
fi
devices=()
for card in "$@"; do
    device="/dev/davinci$card"
    if [[ ! $card =~ ^(0|[1-9][0-9]*)$ || ! -c $device ]]; then
        echo "ERROR invalid physical card: $card" >&2
        exit 2
    fi
    devices+=(--device "$device:$device")
done
for device in /dev/davinci_manager /dev/hisi_hdc /dev/devmm_svm /dev/hisi_soc_cache_mgmt \
              /dev/ummu/tid /dev/ubagg /dev/ubmempfd /dev/uburma/* /dev/ubcore/*; do
    if [[ -c $device ]]; then
        devices+=(--device "$device:$device")
    fi
done
mounts=(-v "$work:$work")
case "$script_dir/" in
    "$work/"*) ;;
    *) mounts+=(-v "$script_dir:$script_dir:ro") ;;
esac

docker run -d --name "$container" --pull never --network host --read-only --log-driver none \
    --shm-size 2g --ulimit memlock=-1:-1 --cap-add IPC_LOCK --security-opt seccomp=unconfined \
    "${devices[@]}" "${mounts[@]}" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -v "$runtime/mf_logs:/var/log/memfabric_hybrid" -v "$runtime/tmp:/tmp" \
    -e HOME="$runtime/home" -e TMPDIR="$runtime/tmp" -e XDG_CACHE_HOME="$runtime/cache" \
    -e ASCEND_PROCESS_LOG_PATH="$runtime/plog" -e ASCEND_WORK_PATH="$runtime/home" \
    -e PYTHONDONTWRITEBYTECODE=1 \
    -w "$work" --entrypoint /bin/bash "$image" -c 'exec sleep infinity'
