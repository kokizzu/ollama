#!/bin/sh

set -eu

repo_root=$(git rev-parse --show-toplevel)
stage=${1:-}
gocache_dir="$repo_root/build/bench/test/go-cache"

case "$stage" in
api-llm-server)
	mkdir -p "$gocache_dir"
	GOCACHE="$gocache_dir" go test ./api ./envconfig ./llm ./server -count=1
	;;
model-renderers)
	mkdir -p "$gocache_dir"
	GOCACHE="$gocache_dir" go test ./model/renderers ./model/parsers -count=1
	;;
*)
	printf 'usage: %s {api-llm-server|model-renderers}\n' "$0" >&2
	exit 2
	;;
esac
