# Benchmark and profiling targets
.PHONY: bench-plan-baseline bench-plan-fork bench-probe-vulkan bench-probe-vulkan-flash bench-verify-baseline bench-verify-fork-vulkan bench-build-baseline bench-build-baseline-vulkan bench-build-fork-vulkan bench-prepare-models bench-validate-matrix bench-test-harness bench-plan-checkpoint-jsonl bench-apply-checkpoint-jsonl bench-update-checkpoint-jsonl bench-prepare-mmlu-pro bench-run-mmlu-pro bench-score-mmlu-pro bench-prepare-ifbench bench-verify-ifbench bench-run-ifbench bench-score-ifbench bench-prepare-longbench-v2 bench-verify-longbench-v2 bench-run-longbench-v2 bench-score-longbench-v2 bench-prepare-gpqa bench-verify-gpqa bench-run-gpqa bench-score-gpqa bench-run-hardware bench-run-remaining-models bench-plan-remaining-models-schedule bench-schedule-remaining-models bench-verify-remaining-models-schedule bench-diagnose-remaining-models-schedule bench-diagnose-correctness bench-report bench-merge-report bench-final-report bench-open-final-report model-store-plan-remove model-store-remove-reviewed model-store-verify-removal model-store-verify-partials model-store-plan-partial-quarantine model-store-quarantine-partials model-store-rollback-partials test-api-llm-server test-model-renderers

OLLAMA_MODEL_STORE ?= /mnt/team512/.ollama/models
OLLAMA_MODEL_STORE_RUNNER ?= $(CURDIR)/build/bench/fork-vulkan/ollama
OLLAMA_BENCH_MODELS ?= qwen3:1.7b,qwen3:30b,qwen3.5:4b-mtp-q4_K_M,qwen3.5:9b-q4_K_M,mimo-v2.6:9b-q4_K_M,gemma4:e4b-it-qat
OLLAMA_BENCH_VARIANTS ?= upstream-default,fork-automatic
OLLAMA_BENCH_REPEATS ?= 3
OLLAMA_BENCH_CONTEXT ?= 8192
OLLAMA_BENCH_RESULT_FILES ?=
OLLAMA_BENCH_MERGED_RESULTS ?= benchmarks/results/rx6600xt-20261220-final.jsonl
OLLAMA_REMOVE_MODELS ?= qwen3:4b,nanbeige/Nanbeige4.3-3B:q4_k_m
BENCH_CHECKPOINT_SOURCE ?=
BENCH_CHECKPOINT_DEST ?=
MMLU_PRO_CACHE_ROOT ?= /mnt/team512/discardable/public-benchmark-cache/mmlu-pro-20261224
MMLU_PRO_DATA_DIR ?= $(MMLU_PRO_CACHE_ROOT)/data
MMLU_PRO_UV_CACHE_DIR ?= $(MMLU_PRO_CACHE_ROOT)/uv-cache
MMLU_PRO_RESULTS_DIR ?= $(CURDIR)/benchmarks/results
MMLU_PRO_MODE ?= thinking
MMLU_PRO_CONTEXT ?= 8192
IFBENCH_ROOT ?= $(CURDIR)/benchmarks/results/ifbench-20261224
IFBENCH_DATA_DIR ?= $(IFBENCH_ROOT)/data
IFBENCH_UV_CACHE_DIR ?= $(IFBENCH_ROOT)/uv-cache
IFBENCH_RESULTS_DIR ?= $(CURDIR)/benchmarks/results
IFBENCH_MODE ?= thinking
IFBENCH_CONTEXT ?= 8192
LONGBENCH_ROOT ?= $(CURDIR)/benchmarks/results/longbench-v2-20261224
LONGBENCH_DATA_DIR ?= $(LONGBENCH_ROOT)/data
LONGBENCH_TOKENIZER ?= $(LONGBENCH_ROOT)/tokenizer.json
LONGBENCH_UV_CACHE_DIR ?= $(LONGBENCH_ROOT)/uv-cache
LONGBENCH_RESULTS_DIR ?= $(CURDIR)/benchmarks/results
LONGBENCH_MODE ?= no-thinking
LONGBENCH_CONTEXT ?= 16384
GPQA_ROOT ?= $(CURDIR)/benchmarks/results/gpqa-20261224
GPQA_ARCHIVE ?= $(GPQA_ROOT)/dataset.zip
GPQA_DATA_DIR ?= $(GPQA_ROOT)/data
GPQA_RESULTS_DIR ?= $(CURDIR)/benchmarks/results
GPQA_BENCH_HELPER ?=
GPQA_VARIANT ?= diamond
GPQA_REPEATS ?= 4
GPQA_LIMIT ?=
GPQA_CONTEXT ?= 8192

bench-plan-baseline:
	sh scripts/bench_ollama.sh plan baseline

bench-plan-fork:
	sh scripts/bench_ollama.sh plan fork

bench-probe-vulkan:
	sh scripts/bench_ollama.sh probe-vulkan baseline

bench-probe-vulkan-flash:
	sh scripts/bench_ollama.sh probe-vulkan baseline flash

bench-verify-baseline:
	sh scripts/bench_ollama.sh verify-vulkan baseline

bench-verify-fork-vulkan:
	sh scripts/bench_ollama.sh verify-vulkan fork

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

bench-test-harness:
	python3 -m unittest discover -s scripts -p 'test_*.py'

bench-plan-checkpoint-jsonl:
	PYTHONDONTWRITEBYTECODE=1 python3 scripts/benchmark_checkpoint.py plan '$(BENCH_CHECKPOINT_SOURCE)' '$(BENCH_CHECKPOINT_DEST)'

bench-apply-checkpoint-jsonl:
	PYTHONDONTWRITEBYTECODE=1 python3 scripts/benchmark_checkpoint.py apply '$(BENCH_CHECKPOINT_SOURCE)' '$(BENCH_CHECKPOINT_DEST)'

bench-update-checkpoint-jsonl:
	PYTHONDONTWRITEBYTECODE=1 python3 scripts/benchmark_checkpoint.py apply '$(BENCH_CHECKPOINT_SOURCE)' '$(BENCH_CHECKPOINT_DEST)' --replace

bench-prepare-mmlu-pro:
	UV_CACHE_DIR='$(MMLU_PRO_UV_CACHE_DIR)' uv run --python /usr/bin/python3 --with pyarrow --with 'numpy>=2' python3 scripts/benchmark_mmlu_pro.py prepare --data-dir '$(MMLU_PRO_DATA_DIR)'

bench-run-mmlu-pro:
	UV_CACHE_DIR='$(MMLU_PRO_UV_CACHE_DIR)' uv run --python /usr/bin/python3 --with pyarrow --with 'numpy>=2' python3 scripts/benchmark_mmlu_pro.py run --mode '$(MMLU_PRO_MODE)' --context '$(MMLU_PRO_CONTEXT)' --data-dir '$(MMLU_PRO_DATA_DIR)' --results-dir '$(MMLU_PRO_RESULTS_DIR)'

bench-score-mmlu-pro:
	UV_CACHE_DIR='$(MMLU_PRO_UV_CACHE_DIR)' uv run --python /usr/bin/python3 --with pyarrow --with 'numpy>=2' python3 scripts/benchmark_mmlu_pro.py score --mode '$(MMLU_PRO_MODE)' --context '$(MMLU_PRO_CONTEXT)' --data-dir '$(MMLU_PRO_DATA_DIR)' --results-dir '$(MMLU_PRO_RESULTS_DIR)'

bench-prepare-ifbench:
	python3 scripts/benchmark_ifbench.py prepare --data-dir '$(IFBENCH_DATA_DIR)'

bench-verify-ifbench:
	UV_CACHE_DIR='$(IFBENCH_UV_CACHE_DIR)' uv run --python /usr/bin/python3 --with 'ifbench @ git+https://github.com/allenai/IFBench.git@36e538d6c7fd293a810c662db36f2e359f87855d' python3 scripts/benchmark_ifbench.py validate --data-dir '$(IFBENCH_DATA_DIR)'

bench-run-ifbench:
	UV_CACHE_DIR='$(IFBENCH_UV_CACHE_DIR)' uv run --python /usr/bin/python3 --with 'ifbench @ git+https://github.com/allenai/IFBench.git@36e538d6c7fd293a810c662db36f2e359f87855d' python3 scripts/benchmark_ifbench.py run --mode '$(IFBENCH_MODE)' --context '$(IFBENCH_CONTEXT)' --data-dir '$(IFBENCH_DATA_DIR)' --results-dir '$(IFBENCH_RESULTS_DIR)'

bench-score-ifbench:
	UV_CACHE_DIR='$(IFBENCH_UV_CACHE_DIR)' uv run --python /usr/bin/python3 --with 'ifbench @ git+https://github.com/allenai/IFBench.git@36e538d6c7fd293a810c662db36f2e359f87855d' python3 scripts/benchmark_ifbench.py score --mode '$(IFBENCH_MODE)' --context '$(IFBENCH_CONTEXT)' --data-dir '$(IFBENCH_DATA_DIR)' --results-dir '$(IFBENCH_RESULTS_DIR)'

bench-prepare-longbench-v2:
	UV_CACHE_DIR='$(LONGBENCH_UV_CACHE_DIR)' uv run --python /usr/bin/python3 --with tokenizers python3 scripts/benchmark_longbench_v2.py prepare --data-dir '$(LONGBENCH_DATA_DIR)' --tokenizer '$(LONGBENCH_TOKENIZER)'

bench-verify-longbench-v2:
	UV_CACHE_DIR='$(LONGBENCH_UV_CACHE_DIR)' uv run --python /usr/bin/python3 --with tokenizers python3 scripts/benchmark_longbench_v2.py validate --data-dir '$(LONGBENCH_DATA_DIR)' --tokenizer '$(LONGBENCH_TOKENIZER)'

bench-run-longbench-v2:
	UV_CACHE_DIR='$(LONGBENCH_UV_CACHE_DIR)' uv run --python /usr/bin/python3 --with tokenizers python3 scripts/benchmark_longbench_v2.py run --mode '$(LONGBENCH_MODE)' --context '$(LONGBENCH_CONTEXT)' --data-dir '$(LONGBENCH_DATA_DIR)' --tokenizer '$(LONGBENCH_TOKENIZER)' --results-dir '$(LONGBENCH_RESULTS_DIR)'

bench-score-longbench-v2:
	UV_CACHE_DIR='$(LONGBENCH_UV_CACHE_DIR)' uv run --python /usr/bin/python3 --with tokenizers python3 scripts/benchmark_longbench_v2.py score --mode '$(LONGBENCH_MODE)' --context '$(LONGBENCH_CONTEXT)' --data-dir '$(LONGBENCH_DATA_DIR)' --tokenizer '$(LONGBENCH_TOKENIZER)' --results-dir '$(LONGBENCH_RESULTS_DIR)'

bench-prepare-gpqa:
	python3 scripts/benchmark_gpqa.py prepare --archive '$(GPQA_ARCHIVE)' --data-dir '$(GPQA_DATA_DIR)'

bench-verify-gpqa:
	python3 scripts/benchmark_gpqa.py validate --archive '$(GPQA_ARCHIVE)' --data-dir '$(GPQA_DATA_DIR)'

bench-run-gpqa:
	python3 scripts/benchmark_gpqa.py run --archive '$(GPQA_ARCHIVE)' --data-dir '$(GPQA_DATA_DIR)' --results-dir '$(GPQA_RESULTS_DIR)' --bench-helper '$(GPQA_BENCH_HELPER)' --variant '$(GPQA_VARIANT)' --repeats '$(GPQA_REPEATS)' $(if $(GPQA_LIMIT),--limit $(GPQA_LIMIT),) --context '$(GPQA_CONTEXT)'

bench-score-gpqa:
	python3 scripts/benchmark_gpqa.py score --data-dir '$(GPQA_DATA_DIR)' --results-dir '$(GPQA_RESULTS_DIR)' --variant '$(GPQA_VARIANT)' --repeats '$(GPQA_REPEATS)' $(if $(GPQA_LIMIT),--limit $(GPQA_LIMIT),) --context '$(GPQA_CONTEXT)'

bench-run-hardware:
	python3 scripts/benchmark_matrix.py run

bench-run-remaining-models:
	OLLAMA_BENCH_MODEL_STORE='$(OLLAMA_MODEL_STORE)' OLLAMA_BENCH_MODELS='$(OLLAMA_BENCH_MODELS)' \
	python3 scripts/benchmark_matrix.py pull
	OLLAMA_BENCH_MODEL_STORE='$(OLLAMA_MODEL_STORE)' \
	OLLAMA_BENCH_MODELS='$(OLLAMA_BENCH_MODELS)' \
	OLLAMA_BENCH_VARIANTS='$(OLLAMA_BENCH_VARIANTS)' \
	OLLAMA_BENCH_REPEATS='$(OLLAMA_BENCH_REPEATS)' OLLAMA_BENCH_CONTEXT='$(OLLAMA_BENCH_CONTEXT)' \
	python3 scripts/benchmark_matrix.py run
	python3 scripts/benchmark_matrix.py report

bench-plan-remaining-models-schedule:
	sh scripts/schedule_remaining_models.sh plan

bench-schedule-remaining-models:
	sh scripts/schedule_remaining_models.sh apply

bench-verify-remaining-models-schedule:
	sh scripts/schedule_remaining_models.sh verify

bench-diagnose-remaining-models-schedule:
	sh scripts/schedule_remaining_models.sh diagnose

bench-diagnose-correctness:
	python3 scripts/benchmark_matrix.py diagnose

bench-report:
	python3 scripts/benchmark_matrix.py report

bench-merge-report:
	python3 scripts/benchmark_matrix.py merge-report $(OLLAMA_BENCH_RESULT_FILES) '$(OLLAMA_BENCH_MERGED_RESULTS)'

bench-final-report:
	python3 scripts/benchmark_final_report.py

bench-open-final-report:
	python3 scripts/benchmark_final_report.py open

# Local model-store maintenance
model-store-plan-remove:
	PYTHONDONTWRITEBYTECODE=1 OLLAMA_BENCH_MODEL_STORE='$(OLLAMA_MODEL_STORE)' OLLAMA_REMOVE_MODELS='$(OLLAMA_REMOVE_MODELS)' OLLAMA_REMOVE_RUNNER='$(OLLAMA_MODEL_STORE_RUNNER)' python3 scripts/manage_model_store.py plan

model-store-remove-reviewed:
	PYTHONDONTWRITEBYTECODE=1 OLLAMA_BENCH_MODEL_STORE='$(OLLAMA_MODEL_STORE)' OLLAMA_REMOVE_MODELS='$(OLLAMA_REMOVE_MODELS)' OLLAMA_REMOVE_RUNNER='$(OLLAMA_MODEL_STORE_RUNNER)' python3 scripts/manage_model_store.py apply

model-store-verify-removal:
	PYTHONDONTWRITEBYTECODE=1 OLLAMA_BENCH_MODEL_STORE='$(OLLAMA_MODEL_STORE)' OLLAMA_REMOVE_MODELS='$(OLLAMA_REMOVE_MODELS)' OLLAMA_REMOVE_RUNNER='$(OLLAMA_MODEL_STORE_RUNNER)' python3 scripts/manage_model_store.py verify

model-store-verify-partials:
	PYTHONDONTWRITEBYTECODE=1 OLLAMA_BENCH_MODEL_STORE='$(OLLAMA_MODEL_STORE)' OLLAMA_PARTIAL_DIGESTS='$(OLLAMA_PARTIAL_DIGESTS)' python3 scripts/manage_model_store.py verify-partials

model-store-plan-partial-quarantine:
	PYTHONDONTWRITEBYTECODE=1 OLLAMA_BENCH_MODEL_STORE='$(OLLAMA_MODEL_STORE)' OLLAMA_PARTIAL_DIGESTS='$(OLLAMA_PARTIAL_DIGESTS)' OLLAMA_PARTIAL_PLAN='$(OLLAMA_PARTIAL_PLAN)' OLLAMA_PARTIAL_QUARANTINE_ROOT='$(OLLAMA_PARTIAL_QUARANTINE_ROOT)' python3 scripts/manage_model_store.py plan-partials

model-store-quarantine-partials:
	PYTHONDONTWRITEBYTECODE=1 OLLAMA_BENCH_MODEL_STORE='$(OLLAMA_MODEL_STORE)' OLLAMA_PARTIAL_PLAN='$(OLLAMA_PARTIAL_PLAN)' python3 scripts/manage_model_store.py quarantine-partials

model-store-rollback-partials:
	PYTHONDONTWRITEBYTECODE=1 OLLAMA_BENCH_MODEL_STORE='$(OLLAMA_MODEL_STORE)' OLLAMA_PARTIAL_PLAN='$(OLLAMA_PARTIAL_PLAN)' python3 scripts/manage_model_store.py rollback-partials

# Go API and inference package tests
test-api-llm-server:
	sh scripts/test_ollama.sh api-llm-server

test-model-renderers:
	sh scripts/test_ollama.sh model-renderers
