#!/bin/sh
set -eu

wheelhouse_dir=${1:?"usage: verify-offline-wheelhouse.sh WHEELHOUSE_DIR SOURCE_DIR"}
source_dir=${2:?"usage: verify-offline-wheelhouse.sh WHEELHOUSE_DIR SOURCE_DIR"}

test -f "${source_dir}/pyproject.toml"
test -d "${source_dir}/dsnnml"

python -m pip install \
  --no-index \
  --find-links="${wheelhouse_dir}" \
  --no-cache-dir \
  "pip==25.0.1" \
  "setuptools==75.3.2" \
  "wheel==0.45.1" \
  "torch==2.4.1+cpu" \
  --requirement "${source_dir}/deployment/docker/requirements-service-py38.lock"

project_stage=$(mktemp -d)
trap 'rm -rf "${project_stage}"' EXIT HUP INT TERM
cp "${source_dir}/pyproject.toml" "${project_stage}/pyproject.toml"
cp -R "${source_dir}/dsnnml" "${project_stage}/dsnnml"

python -m pip install \
  --no-index \
  --find-links="${wheelhouse_dir}" \
  --no-build-isolation \
  --no-deps \
  "${project_stage}"

python -m pip check
python -c 'import dsnnml, fastapi, onnxruntime, torch; assert torch.__version__ == "2.4.1+cpu", torch.__version__; assert torch.version.cuda is None; print("OFFLINE_WHEELHOUSE_OK", torch.__version__)'
