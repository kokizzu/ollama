# Benchmark and profiling targets
.PHONY: bench-plan-baseline bench-probe-vulkan bench-probe-vulkan-flash bench-verify-baseline bench-build-baseline bench-build-baseline-vulkan test-mtp-default

bench-plan-baseline:
	sh scripts/bench_ollama.sh plan baseline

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

# Focused optimization tests
test-mtp-default:
	sh scripts/test_ollama.sh mtp-default
