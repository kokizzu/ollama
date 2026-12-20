#!/bin/sh

set -eu

repo_root=$(git rev-parse --show-toplevel)
baseline_commit=${OLLAMA_BENCH_BASELINE_COMMIT:-8a71c43b48a2f3adc89651b62d0ee95060f08cea}
bench_root=${OLLAMA_BENCH_BUILD_ROOT:-"$repo_root/build/bench"}
baseline_dir="$bench_root/upstream-baseline"
baseline_source="$baseline_dir/source"
baseline_source_stage="$baseline_dir/source.stage"
baseline_archive="$baseline_dir/upstream-baseline.tar"
baseline_marker="$baseline_dir/source.commit"
fork_dir="$bench_root/fork-vulkan"
gocache_dir=${OLLAMA_BENCH_GOCACHE:-"$baseline_dir/go-cache"}
shader_tool_dir="$baseline_dir/tool-bin"
spirv_headers_source="$baseline_dir/_deps/spirv-headers-src"
spirv_headers_build="$baseline_dir/spirv-headers-build"
spirv_headers_prefix="$baseline_dir/spirv-headers"
shader_generator_source="$baseline_dir/_deps/llama_cpp-src/ggml/src/ggml-vulkan/vulkan-shaders"
shader_generator_build="$baseline_dir/llama-server-vulkan/_deps/llama_cpp-build/ggml/src/ggml-vulkan/vulkan-shaders-gen-prefix/src/vulkan-shaders-gen-build"
spirv_headers_tag=vulkan-sdk-1.3.280
spirv_headers_commit=8b246ff75c6615ba4532fe4fde20f1be090c3764
jobs=${OLLAMA_BENCH_BUILD_JOBS:-8}
cmake_bin=${OLLAMA_BENCH_CMAKE_BIN:-}
stage=${1:-}
variant=${2:-}
probe_variant=${3:-arange}
timed_stage=
timed_start_epoch=
timed_start_utc=

report_timing_failure() {
	status=$?
	if [ "$status" -ne 0 ] && [ -n "$timed_stage" ]; then
		failed_epoch=$(date +%s)
		failed_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
		printf '%s=failure\n' "$timed_stage" >&2
		printf 'start_utc=%s\n' "$timed_start_utc" >&2
		printf 'end_utc=%s\n' "$failed_utc" >&2
		printf 'elapsed_seconds=%s\n' "$((failed_epoch - timed_start_epoch))" >&2
	fi
}
trap report_timing_failure EXIT

if [ -z "$cmake_bin" ]; then
	if [ -x /usr/bin/cmake ]; then
		cmake_bin=/usr/bin/cmake
	else
		cmake_bin=$(command -v cmake)
	fi
fi

if [ "$variant" != "baseline" ] && [ "$variant" != "fork" ]; then
	printf 'usage: %s {plan|probe-vulkan|verify-baseline|build|build-vulkan|build-fork} {baseline|fork}\n' "$0" >&2
	exit 2
fi

if [ "$variant" = "baseline" ]; then
	source_commit=$baseline_commit
	source_ref='ollama/ollama main'
	llama_cpp_version=$(git -C "$repo_root" show "$baseline_commit:LLAMA_CPP_VERSION")
else
	source_commit=$(git -C "$repo_root" rev-parse HEAD)
	source_ref=$(git -C "$repo_root" branch --show-current)
	llama_cpp_version=$(cat "$repo_root/LLAMA_CPP_VERSION")
fi

prepare_baseline_source() {
	if [ -f "$baseline_marker" ]; then
		marker_commit=$(cat "$baseline_marker")
		if [ "$marker_commit" != "$baseline_commit" ]; then
			printf 'baseline source marker mismatch: %s\n' "$baseline_marker" >&2
			exit 1
		fi
		if [ ! -f "$baseline_source/CMakeLists.txt" ]; then
			printf 'verified baseline source is missing: %s\n' "$baseline_source" >&2
			exit 1
		fi
		return
	fi
	if [ -e "$baseline_source" ] || [ -e "$baseline_source_stage" ]; then
		printf 'baseline source path exists without a verified marker: %s\n' "$baseline_source" >&2
		exit 1
	fi
	mkdir -p "$baseline_dir"
	if [ ! -f "$baseline_archive" ]; then
		git -C "$repo_root" archive --format=tar "$baseline_commit" > "$baseline_archive"
	fi
	tar -tf "$baseline_archive" >/dev/null
	mkdir -p "$baseline_source_stage"
	tar -xf "$baseline_archive" -C "$baseline_source_stage"
	if [ ! -f "$baseline_source_stage/CMakeLists.txt" ] || [ ! -f "$baseline_source_stage/LLAMA_CPP_VERSION" ]; then
		printf 'upstream source archive is incomplete: %s\n' "$baseline_archive" >&2
		exit 1
	fi
	mv "$baseline_source_stage" "$baseline_source"
	printf '%s\n' "$baseline_commit" > "$baseline_marker"
}

configure_baseline() {
	"$cmake_bin" -S "$baseline_source" -B "$baseline_dir" \
		-DCMAKE_BUILD_TYPE=Release \
		-DOLLAMA_LLAMA_BACKENDS=vulkan \
		-DOLLAMA_GO_OUTPUT="$baseline_dir/ollama"
}

configure_fork() {
	"$cmake_bin" -S "$repo_root" -B "$fork_dir" \
		-DCMAKE_BUILD_TYPE=Release \
		-DOLLAMA_LLAMA_BACKENDS=vulkan \
		-DOLLAMA_GO_OUTPUT="$fork_dir/ollama" \
		-DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP="$baseline_dir/_deps/llama_cpp-src"
}

prepare_shader_compiler() {
	if [ -x /usr/bin/glslc ]; then
		return
	fi
	if [ ! -x /usr/bin/glslangValidator ]; then
		printf 'Vulkan build requires glslc or glslangValidator\n' >&2
		exit 1
	fi

	mkdir -p "$shader_tool_dir"
	cat > "$shader_tool_dir/glslc" <<'EOF'
#!/bin/bash
set -euo pipefail

args=(-V)
source_file=
output_file=
dep_file=
while (($#)); do
	case "$1" in
		-fshader-stage=compute) args+=(-S comp) ;;
		--target-env=*) args+=(--target-env "${1#*=}") ;;
		-o)
			shift
			output_file=$1
			if [[ "$output_file" == "-" ]]; then
				args+=(-o /dev/null)
			else
				args+=(-o "$output_file")
			fi
			;;
		-O) args+=(-Os) ;;
		-MD) ;;
		-MF)
			shift
			dep_file=$1
			;;
		*)
			if [[ "$1" != -* ]]; then
				source_file=$1
			else
				args+=("$1")
			fi
			;;
	esac
	shift
done

source_dir=${source_file%/*}
args+=("-I$source_dir")
wrapper_dir=${0%/*}
source_temp=$(mktemp "$wrapper_dir/glslang.XXXXXX")
compiler_log=$(mktemp "$wrapper_dir/glslang-log.XXXXXX")
trap 'rm -f -- "$source_temp" "$compiler_log"' EXIT
awk 'NR == 1 { print; print "#extension GL_GOOGLE_include_directive : require"; next } { print }' "$source_file" > "$source_temp"
args+=("$source_temp")
if /usr/bin/glslangValidator "${args[@]}" > "$compiler_log" 2>&1; then
	cat "$compiler_log"
else
	cat "$compiler_log" >&2
	exit 1
fi
if [[ -n "$dep_file" ]]; then
	printf '%s: %s\n' "$output_file" "$source_file" > "$dep_file"
fi
EOF
	chmod 0755 "$shader_tool_dir/glslc"
}

prepare_spirv_headers() {
	if [ ! -d "$spirv_headers_source/.git" ]; then
		mkdir -p "$(dirname "$spirv_headers_source")"
		git clone --depth=1 --branch "$spirv_headers_tag" \
			https://github.com/KhronosGroup/SPIRV-Headers.git "$spirv_headers_source"
	fi
	actual_commit=$(git -C "$spirv_headers_source" rev-parse HEAD)
	if [ "$actual_commit" != "$spirv_headers_commit" ]; then
		printf 'SPIRV-Headers revision mismatch: got %s, expected %s\n' "$actual_commit" "$spirv_headers_commit" >&2
		exit 1
	fi
	if [ -f "$spirv_headers_prefix/share/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake" ]; then
		return
	fi
	"$cmake_bin" -S "$spirv_headers_source" -B "$spirv_headers_build" \
		-DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_INSTALL_PREFIX="$spirv_headers_prefix" \
		-DSPIRV_HEADERS_ENABLE_TESTS=OFF
	"$cmake_bin" --build "$spirv_headers_build" --parallel "$jobs"
	"$cmake_bin" --install "$spirv_headers_build"
}

reset_shader_feature_cache() {
	build_dir=${1:-$shader_generator_build}
	if [ -f "$build_dir/CMakeCache.txt" ] && rg -q \
		'^GGML_VULKAN_(COOPMAT2_DECODE_VECTOR|INTEGER_DOT|BFLOAT16|FLOAT_E2M1|FLOAT_E4M3)_GLSLC_SUPPORT:.*=ON$' \
		"$build_dir/CMakeCache.txt"; then
		"$cmake_bin" -S "$shader_generator_source" -B "$build_dir" \
			-U 'GGML_VULKAN_*_GLSLC_SUPPORT'
	fi
}

build_with_shader_path() {
	PATH="$shader_tool_dir:$PATH" \
	CMAKE_PREFIX_PATH="$spirv_headers_prefix${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}" \
	CPATH="$spirv_headers_prefix/include${CPATH:+:$CPATH}" \
	GOCACHE="$gocache_dir" "$@"
}

case "$stage" in
plan)
	if [ "$variant" = "baseline" ]; then
		printf 'source_ref=%s (frozen snapshot)\n' "$source_ref"
	else
		printf 'source_ref=%s\n' "$source_ref"
	fi
	printf 'source_commit=%s\n' "$source_commit"
	printf 'llama_cpp_version=%s\n' "$llama_cpp_version"
	printf 'backend=vulkan (RADV expected at runtime)\n'
	printf 'cmake_executable=%s\n' "$cmake_bin"
	"$cmake_bin" --version
	if [ "$variant" = "baseline" ]; then
		printf 'baseline_source=%s\n' "$baseline_source"
		printf 'baseline_archive_commit=%s\n' "$baseline_commit"
		printf 'build_dir=%s\n' "$baseline_dir"
		printf 'go_binary=%s/ollama\n' "$baseline_dir"
		printf 'go_cache=%s\n' "$gocache_dir"
	else
		printf 'source_dir=%s\n' "$repo_root"
		printf 'llama_cpp_source=%s\n' "$baseline_dir/_deps/llama_cpp-src"
		printf 'build_dir=%s\n' "$fork_dir"
		printf 'go_binary=%s/ollama\n' "$fork_dir"
		printf 'go_cache=%s\n' "$gocache_dir"
	fi
	printf 'spirv_headers_tag=%s\n' "$spirv_headers_tag"
	printf 'spirv_headers_commit=%s\n' "$spirv_headers_commit"
	if [ "$variant" = "baseline" ]; then
		printf 'reproduce_build=make -s bench-build-baseline\n'
		printf 'reproduce_vulkan=make -s bench-build-baseline-vulkan\n'
	else
		printf 'reproduce_build=make -s bench-build-fork-vulkan\n'
	fi
	printf 'system_install=none\n'
	;;
probe-vulkan)
	prepare_shader_compiler
	case "$probe_variant" in
		arange)
			"$shader_tool_dir/glslc" \
				-fshader-stage=compute --target-env=vulkan1.2 \
				"$baseline_dir/_deps/llama_cpp-src/ggml/src/ggml-vulkan/vulkan-shaders/arange.comp" \
				-o /dev/null -O -DA_TYPE=float -DD_TYPE=float -DFLOAT_TYPE=float
			;;
		flash)
			"$shader_tool_dir/glslc" \
				-fshader-stage=compute --target-env=vulkan1.2 \
				"$baseline_dir/_deps/llama_cpp-src/ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp" \
				-o /dev/null -O -DACC_TYPE=float -DACC_TYPEV2=vec2 -DACC_TYPEV4=vec4 \
				-DDATA_A_IQ4_NL=1 -DD_TYPE=float -DD_TYPEV4=vec4 -DFA_MMQ_MIXED=1 \
				-DFLOAT_TYPE=float -DFLOAT_TYPEV2=vec2 -DFLOAT_TYPEV4=vec4 -DMMQ=1 -DQ_TYPE=float
			;;
		*)
			printf 'unknown Vulkan shader probe: %s\n' "$probe_variant" >&2
			exit 2
			;;
	esac
	;;
	verify-vulkan)
		if [ "$variant" = "baseline" ]; then
			backend_dir=$baseline_dir
		else
			backend_dir=$fork_dir
		fi
		backend_library="$backend_dir/lib/ollama/vulkan/libggml-vulkan.so"
		server_binary="$backend_dir/lib/ollama/llama-server"
		if [ ! -x "$server_binary" ] || [ ! -f "$backend_library" ]; then
			printf '%s llama-server or Vulkan backend is missing; build it first\n' "$variant" >&2
			exit 1
		fi
		printf 'source_commit=%s\n' "$source_commit"
		printf 'ggml_backend_path=%s\n' "$backend_library"
		GGML_BACKEND_PATH="$backend_library" "$server_binary" --list-devices
		;;
build-vulkan)
	timed_stage=vulkan_backend_build
	timed_start_epoch=$(date +%s)
	timed_start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
	prepare_baseline_source
	configure_baseline
	prepare_shader_compiler
	prepare_spirv_headers
	reset_shader_feature_cache
	build_with_shader_path "$cmake_bin" --build "$baseline_dir" --target ollama-llama-server-vulkan --parallel "$jobs"
	end_epoch=$(date +%s)
	end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
	printf 'vulkan_backend_build=success\n'
	printf 'start_utc=%s\n' "$timed_start_utc"
	printf 'end_utc=%s\n' "$end_utc"
	printf 'elapsed_seconds=%s\n' "$((end_epoch - timed_start_epoch))"
	timed_stage=
	;;
build)
	timed_stage=baseline_build
	timed_start_epoch=$(date +%s)
	timed_start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
	prepare_baseline_source
	configure_baseline
	prepare_shader_compiler
	prepare_spirv_headers
	reset_shader_feature_cache
	build_with_shader_path "$cmake_bin" --build "$baseline_dir" --parallel "$jobs"
	end_epoch=$(date +%s)
	end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
	printf 'baseline_build=success\n'
	printf 'source_ref=%s (frozen snapshot)\n' "$source_ref"
	printf 'source_commit=%s\n' "$source_commit"
	printf 'llama_cpp_version=%s\n' "$llama_cpp_version"
	printf 'backend=vulkan\n'
	printf 'start_utc=%s\n' "$timed_start_utc"
	printf 'end_utc=%s\n' "$end_utc"
	printf 'elapsed_seconds=%s\n' "$((end_epoch - timed_start_epoch))"
	printf 'go_binary=%s/ollama\n' "$baseline_dir"
	printf 'payload_dir=%s/lib/ollama\n' "$baseline_dir"
	timed_stage=
	;;
build-fork)
	timed_stage=fork_vulkan_build
	timed_start_epoch=$(date +%s)
	timed_start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
	if [ ! -f "$baseline_marker" ] || [ ! -d "$baseline_dir/_deps/llama_cpp-src/.git" ]; then
		printf 'verified pinned llama.cpp source is missing; run make -s bench-build-baseline first\n' >&2
		exit 1
	fi
	baseline_llama_cpp_version=$(git -C "$repo_root" show "$baseline_commit:LLAMA_CPP_VERSION")
	if [ "$llama_cpp_version" != "$baseline_llama_cpp_version" ]; then
		printf 'upstream and fork llama.cpp version pins differ\n' >&2
		exit 1
	fi
	llama_cpp_source="$baseline_dir/_deps/llama_cpp-src"
	expected_llama_cpp_commit=$(git -C "$llama_cpp_source" rev-parse "${llama_cpp_version}^{commit}")
	actual_llama_cpp_commit=$(git -C "$llama_cpp_source" rev-parse HEAD)
	if [ "$actual_llama_cpp_commit" != "$expected_llama_cpp_commit" ]; then
		printf 'pinned llama.cpp source revision mismatch for %s\n' "$llama_cpp_version" >&2
		exit 1
	fi
	configure_fork
	prepare_shader_compiler
	prepare_spirv_headers
	reset_shader_feature_cache "$fork_dir/llama-server-vulkan/_deps/llama_cpp-build/ggml/src/ggml-vulkan/vulkan-shaders-gen-prefix/src/vulkan-shaders-gen-build"
	build_with_shader_path "$cmake_bin" --build "$fork_dir" --parallel "$jobs"
	end_epoch=$(date +%s)
	end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
	printf 'fork_vulkan_build=success\n'
	printf 'source_ref=%s\n' "$source_ref"
	printf 'source_commit=%s\n' "$source_commit"
	printf 'llama_cpp_version=%s\n' "$llama_cpp_version"
	printf 'backend=vulkan\n'
	printf 'start_utc=%s\n' "$timed_start_utc"
	printf 'end_utc=%s\n' "$end_utc"
	printf 'elapsed_seconds=%s\n' "$((end_epoch - timed_start_epoch))"
	printf 'go_binary=%s/ollama\n' "$fork_dir"
	printf 'payload_dir=%s/lib/ollama\n' "$fork_dir"
	timed_stage=
	;;
*)
	printf 'usage: %s {plan|probe-vulkan|verify-baseline|build|build-vulkan|build-fork} {baseline|fork}\n' "$0" >&2
	exit 2
	;;
esac
