#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat >&2 <<EOF
Usage:
  bash $0 single <dram|hbm> <device>
  bash $0 same   <dram|hbm> <device0> <device1>
  bash $0 cross  <dram|hbm> <device> <rank:0|1> <rank0-ip>
EOF
    exit 2
}

(( $# >= 3 )) || usage
mode=$1
memory=$2
shift 2
[[ $memory == dram || $memory == hbm ]] || usage

head_ip=127.0.0.1
rank=0
world_size=2
case $mode in
    single) (( $# == 1 )) || usage; cards=("$1"); world_size=1 ;;
    same) (( $# == 2 )) && [[ $1 != "$2" ]] || usage; cards=("$1" "$2") ;;
    cross)
        (( $# == 3 )) && [[ $2 == 0 || $2 == 1 ]] && [[ -n $3 ]] || usage
        cards=("$1")
        rank=$2
        head_ip=$3
        ;;
    *) usage ;;
esac
for card in "${cards[@]}"; do
    [[ $card =~ ^(0|[1-9][0-9]*)$ ]] || usage
done

work=${MF_TEST_WORK_DIR:?Set MF_TEST_WORK_DIR to the test work directory}
work=$(cd -- "$work" && pwd -P)
container=${MF_TEST_CONTAINER:-mf-sxy}
port=${MF_TEST_PORT:-29650}
[[ $port =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65524 )) || usage
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
mkdir -p "$work/results"
result_dir=$(mktemp -d "$work/results/${mode}_${memory}_$(hostname -s)_XXXXXX")
printf 'Results: %s\n' "$result_dir"

run_rank() {
    local rank_id=$1 card_id=$2 status=0
    docker exec \
        -e MF_TEST_WORK_DIR="$work" -e MF_CANN_ROOT="${MF_CANN_ROOT:-/usr/local/Ascend/cann}" \
        -e MF_HYBM_RDMA_SWAP_SPACE_SIZE="${MF_HYBM_RDMA_SWAP_SPACE_SIZE:-64}" \
        -e MF_HYBM_URMA_SWAP_SPACE_SIZE="${MF_HYBM_URMA_SWAP_SPACE_SIZE:-64}" \
        -e MF_HYBM_ENABLE_4K_PAGE="${MF_HYBM_ENABLE_4K_PAGE:-1}" \
        "$container" timeout -k 10 180 bash "$script_dir/run_rank.sh" \
        --rank "$rank_id" --world-size "$world_size" --device "$card_id" \
        --head "$head_ip" --port "$port" --memory "$memory" --output "$result_dir/rank$rank_id.json" \
        >"$result_dir/rank$rank_id.log" 2>&1 || status=$?
    printf '%s\n' "$status" >"$result_dir/rank$rank_id.exitcode"
    if (( status != 0 )); then
        printf 'ERROR rank=%s device=%s exit=%s log=%s\n' \
            "$rank_id" "$card_id" "$status" "$result_dir/rank$rank_id.log" >&2
    else
        tail -n 1 "$result_dir/rank$rank_id.log"
    fi
    return "$status"
}

for card in "${cards[@]}"; do
    if ! docker exec "$container" test -c "/dev/davinci$card"; then
        echo "ERROR card $card is not mapped to $container" >&2
        exit 1
    fi
done
python3 "$script_dir/tests/assert_cards_idle.py" "$result_dir/npu_before.log" "${cards[@]}"
if [[ $mode != same ]]; then
    run_rank "$rank" "${cards[0]}"
    exit
fi

run_rank 0 "${cards[0]}" &
rank0_pid=$!
run_rank 1 "${cards[1]}" &
rank1_pid=$!
status=0
wait "$rank0_pid" || status=$?
wait "$rank1_pid" || status=$?
exit "$status"
