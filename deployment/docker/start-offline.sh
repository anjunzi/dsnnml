#!/bin/bash
# Verify, import and build only. Does NOT start or replace a service.
# Execute only after independently verifying the transport ZIPs.
set -euo pipefail
if [ "$#" != 6 ]; then
  echo 'Usage: bash start-offline.sh ENVIRONMENT RELEASE ENV_CHECKSUM_TABLE_SHA RELEASE_CHECKSUM_TABLE_SHA cpu|gpu NEW_APPLICATION_TAG' >&2
  exit 2
fi
envdir=$(realpath "$1"); release=$(realpath "$2"); envpin=$3; releasepin=$4; variant=$5; app=$6
[[ "$envpin" =~ ^[0-9a-f]{64}$ && "$releasepin" =~ ^[0-9a-f]{64}$ ]] || exit 2
[[ "$variant" == cpu || "$variant" == gpu ]] || exit 2
[[ "$app" =~ ^[a-z0-9][a-z0-9./:_-]+$ ]] || exit 2
verify_table() {
  local dir=$1 pin=$2
  test "$(sha256sum "$dir/SHA256SUMS" | cut -d' ' -f1)" = "$pin"
  test -z "$(find "$dir" -type l -print -quit)"
  (cd "$dir" && sha256sum --strict -c SHA256SUMS >/dev/null)
}
verify_table "$envdir" "$envpin"
verify_table "$release" "$releasepin"
# Ref/id files are covered by the independently approved checksum table.
for kind in cpu gpu; do
  tag=$(cat "$envdir/image-$kind.ref"); expected=$(cat "$envdir/image-$kind.id")
  [[ "$tag" =~ ^[a-z0-9][a-z0-9./:_-]+$ && "$expected" =~ ^sha256:[0-9a-f]{64}$ ]] || exit 1
  existing=$(docker image ls --no-trunc --format '{{.ID}}' "$tag")
  if [ -n "$existing" ] && [ "$existing" != "$expected" ]; then
    echo "Conflicting existing tag refused: $tag" >&2; exit 1
  fi
done
test -z "$(docker image ls --format '{{.ID}}' "$app")" || { echo 'Application tag already exists; use a fresh tag.' >&2; exit 1; }
docker load --input "$envdir/images.tar"
for kind in cpu gpu; do
  test "$(docker image inspect --format '{{.Id}}' "$(cat "$envdir/image-$kind.ref")")" = "$(cat "$envdir/image-$kind.id")"
done
tag=$(cat "$envdir/image-$variant.ref"); expected=$(cat "$envdir/image-$variant.id")
envmanifest=$(sha256sum "$envdir/environment-manifest.json" | cut -d' ' -f1)
manifest=$(sha256sum "$release/release-manifest.json" | cut -d' ' -f1)
docker run --rm --pull=never --network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges:true \
  --mount "type=bind,src=$envdir,dst=/environment,readonly" --mount "type=bind,src=$release,dst=/release,readonly" \
  "$expected" python -B /release/tools/split_delivery_verify.py --environment /environment --environment-sha256 "$envmanifest" --release /release --release-sha256 "$manifest"
torch=2.4.1+cpu; [ "$variant" = cpu ] || torch=2.4.1+cu121
sourcepin=$(cat "$release/source-manifest.sha256")
[[ "$sourcepin" =~ ^[0-9a-f]{64}$ ]] || exit 1
docker build --pull=false --network=none --provenance=false \
  --build-arg "RUNTIME_IMAGE=$tag" --build-arg "SOURCE_MANIFEST_SHA256=$sourcepin" --build-arg "TORCH_VERSION=$torch" \
  --file "$release/Dockerfile.application" --tag "$app" "$release"
test "$(docker image inspect --format '{{.Id}}' "$tag")" = "$expected"
base_layers=$(docker image inspect --format '{{join .RootFS.Layers ","}}' "$expected")
app_layers=$(docker image inspect --format '{{join .RootFS.Layers ","}}' "$app")
[[ "$app_layers" == "$base_layers,"* ]] || { echo 'Application parent layers differ' >&2; exit 1; }
docker run --rm --pull=never --network=none --read-only "$app" python -I /opt/dsnnml/scripts/offline_delivery_identity.py --manifest-sha256 "$sourcepin" --torch-version "$torch"
echo 'Verified local application image; no service started. Record this ID, then configure Compose:'
docker image inspect --format '{{.Id}}' "$app"
