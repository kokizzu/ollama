# Benchmark and profiling targets
.PHONY: bench-plan-baseline bench-plan-fork bench-probe-vulkan bench-probe-vulkan-flash bench-verify-baseline bench-build-baseline bench-build-baseline-vulkan bench-build-fork-vulkan bench-prepare-models bench-validate-matrix bench-run-hardware bench-report test-mtp-default

bench-plan-baseline:
	sh scripts/bench_ollama.sh plan baseline

bench-plan-fork:
	sh scripts/bench_ollama.sh plan fork

bench-probe-vulkan:
	sh scripts/bench_ollama.sh probe-vulkan baseline

bench-probe-vulkan-flash:
	sh scripts/bench_ollama.sh probe-vulkan baseline flash

bench-verify-baseline:
	sh scripts/bench_ollama.sh verify-baseline baseline

bench-build-baseline:
	sh scripts/bench_ollama.sh build baseline

bench-build-baseline-vulkan:
	sh scripts/bench_ollama.sh build-vulkan baseline

bench-build-fork-vulkan:
	sh scripts/bench_ollama.sh build-fork fork

bench-prepare-models:
	python3 scripts/benchmark_matrix.py pull

bench-validate-matrix:
	python3 scripts/benchmark_matrix.py validate

bench-run-hardware:
	python3 scripts/benchmark_matrix.py run

bench-report:
	python3 scripts/benchmark_matrix.py report

# Focused optimization tests
test-mtp-default:
	sh scripts/test_ollama.sh mtp-default
