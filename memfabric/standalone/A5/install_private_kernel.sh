#!/usr/bin/env bash
set -euo pipefail

work=${MF_TEST_WORK_DIR:?Set MF_TEST_WORK_DIR to the test work directory}
sdk=${MF_CANN_ROOT:-/usr/local/Ascend/cann}
prefix="$work/ascend_private"
payload="$work/python/memfabric_hybrid/_kernel/hybm"
test -f "$payload/install.sh"
test -f "$sdk/conf/ascend_package_load.ini"
mkdir -- "$prefix"
mkdir -p "$prefix/conf" "$prefix/opp/vendors/cust"
for entry in "$sdk"/*; do
    name=${entry##*/}
    if [[ $name != conf && $name != opp ]]; then
        ln -s "$entry" "$prefix/$name"
    fi
done
for entry in "$sdk/opp"/*; do
    name=${entry##*/}
    if [[ $name != vendors ]]; then
        ln -s "$entry" "$prefix/opp/$name"
    fi
done
for entry in "$sdk/opp/vendors"/*; do
    [[ -e $entry ]] || continue
    name=${entry##*/}
    if [[ $name != cust ]]; then
        ln -s "$entry" "$prefix/opp/vendors/$name"
    fi
done
cp -L "$sdk/conf/ascend_package_load.ini" "$prefix/conf/ascend_package_load.ini"

export ASCEND_HOME_PATH="$prefix"
bash "$payload/install.sh" --install
bash "$payload/install.sh" --info
bash "$payload/install.sh" --version
installed="$prefix/opp/vendors/cust/op_impl/aicpu/hybm/kernel/cann-hybm-compat.tar.gz"
cmp "$payload/cann-hybm-compat.tar.gz" "$installed"
sha256sum "$installed"
