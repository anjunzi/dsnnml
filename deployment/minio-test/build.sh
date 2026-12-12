#!/bin/sh
# Explicitly authorized, unmaintained community test build; NOT production.
set -eu
source_dir=$1
toolchain_dir=$2
build_dir=$3
test -f "$source_dir/go.mod"
test -x "$toolchain_dir/go/bin/go"
test ! -e "$build_dir/minio"
mkdir -p "$build_dir"
export GOCACHE="$build_dir/go-cache"
export GOMODCACHE="$build_dir/go-modules"
export GOTOOLCHAIN=local
export GOMAXPROCS=2
export CGO_ENABLED=0
export GOPROXY=https://proxy.golang.org
export GOSUMDB=sum.golang.org
cd "$source_dir"
"$toolchain_dir/go/bin/go" version
"$toolchain_dir/go/bin/go" build -p=2 -mod=readonly -buildvcs=false -trimpath \
  -ldflags '-s -w -X github.com/minio/minio/cmd.Version=2025-10-15T17:29:55Z -X github.com/minio/minio/cmd.ReleaseTag=RELEASE.2025-10-15T17-29-55Z.DSNNML-ISOLATED -X github.com/minio/minio/cmd.CommitID=9e49d5e7a648f00e26f2246f4dc28e6b07f8c84a -X github.com/minio/minio/cmd.ShortCommitID=9e49d5e7a648f' \
  -o "$build_dir/minio" .
"$build_dir/minio" --version
