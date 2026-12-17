#!/bin/sh

set -eu

repo_root=$(git rev-parse --show-toplevel)
stage=${1:-}
gocache_dir="$repo_root/build/bench/test/go-cache"

case "$stage" in
mtp-default)
	mkdir -p "$gocache_dir"
	GOCACHE="$gocache_dir" go test ./server -run '^TestModelOptionsDraftNumPredictDefault$' -count=1
	;;
*)
	printf 'usage: %s mtp-default\n' "$0" >&2
	exit 2
	;;
esac
