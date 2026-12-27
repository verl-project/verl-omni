#!/usr/bin/env bash
set -euo pipefail

cache_repo=${1:?missing shared checkout path}
work_repo=${2:?missing local checkout path}
role=${3:?missing node role}

if [[ "$role" == worker ]]; then
    cat "/usr/local/Ascend/ascend-toolkit/latest/$(uname -i)"-linux/ascend_toolkit_install.info
    npu-smi info
fi

test -d "$cache_repo"
rm -rf -- "$work_repo"
mkdir -p -- "$work_repo"
cp -a -- "$cache_repo/." "$work_repo/"
cd "$work_repo"

python -m pip list
# Build isolation would download setuptools on every pod; the image already carries it.
python -m pip install --no-deps --no-build-isolation -e "$work_repo"
python -m pip list
