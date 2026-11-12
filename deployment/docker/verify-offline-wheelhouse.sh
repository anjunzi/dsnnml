#!/bin/sh
set -eu

wheelhouse_dir=${1:?"usage: verify-offline-wheelhouse.sh WHEELHOUSE_DIR SOURCE_DIR REVIEWED_MANIFEST_SHA256 [--feature NAME ...]"}
source_dir=${2:?"usage: verify-offline-wheelhouse.sh WHEELHOUSE_DIR SOURCE_DIR REVIEWED_MANIFEST_SHA256 [--feature NAME ...]"}
manifest_sha256=${3:?"reviewed manifest SHA-256 is required; do not derive approval from the received bundle"}
shift 3
# Only feature pairs may follow the three fixed inputs. Do not allow a trailing
# --manifest/--lock-file argument to override the approved inputs in argparse.
(
  while [ "$#" -gt 0 ]; do
    if [ "$1" != "--feature" ]; then
      printf '%s\n' 'only --feature NAME pairs may follow the approved inputs' >&2
      exit 2
    fi
    if [ "$#" -lt 2 ]; then
      printf '%s\n' '--feature requires a name' >&2
      exit 2
    fi
    shift 2
  done
)
wheelhouse_dir=$(cd "${wheelhouse_dir}" && pwd -P)
source_dir=$(cd "${source_dir}" && pwd -P)

test -f "${source_dir}/pyproject.toml"
test -d "${source_dir}/dsnnml"

# Fail before executing any wheel code, just as Dockerfile.offline does.
python "${source_dir}/scripts/verify_wheelhouse_bootstrap.py" \
  --wheelhouse-dir "${wheelhouse_dir}" \
  --manifest "${wheelhouse_dir}/wheelhouse-manifest.json" \
  --lock-file "${source_dir}/deployment/docker/requirements-service-py38.lock" \
  --expected-manifest-sha256 "${manifest_sha256}" "$@"

python -m pip install \
  --no-index \
  --find-links="${wheelhouse_dir}" \
  --no-cache-dir \
  --no-deps \
  "pip==25.0.1" \
  "setuptools==75.3.2" \
  "wheel==0.45.1" \
  "packaging==26.2"

# This module needs packaging, but does not need the algorithm runtime installed.
# Use the supplied source explicitly, not an unrelated installed dsnnml package.
(
  cd "${source_dir}"
  python -m dsnnml.service.wheelhouse_verify_cli \
    --wheelhouse-dir "${wheelhouse_dir}" \
    --lock-file "${source_dir}/deployment/docker/requirements-service-py38.lock" "$@"
)

python -m pip install \
  --no-index \
  --find-links="${wheelhouse_dir}" \
  --no-cache-dir \
  --no-deps \
  "torch==2.4.1+cpu" \
  --requirement "${source_dir}/deployment/docker/requirements-service-py38.lock"

# Both real gates have accepted these exact feature pairs and fixed lock paths.
# Install all selected pins before pip check; never resolve an unlisted extra.
while [ "$#" -gt 0 ]; do
  python -m pip install \
    --no-index \
    --find-links="${wheelhouse_dir}" \
    --no-cache-dir \
    --no-deps \
    --requirement "${source_dir}/deployment/docker/requirements-${2}-py38.lock"
  shift 2
done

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
python "${source_dir}/scripts/verify_native_imports.py" --timeout-seconds 20
python -c 'import dsnnml, fastapi, onnxruntime, torch; assert torch.__version__ == "2.4.1+cpu", torch.__version__; assert torch.version.cuda is None; print("OFFLINE_WHEELHOUSE_OK", torch.__version__)'
