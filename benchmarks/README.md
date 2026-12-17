# Local Vulkan optimization benchmarks

These scripts compare the frozen upstream build with this checkout on the
machine running the tests. They use a private Ollama server on a temporary
localhost port and never stop or replace the installed Ollama service.

## Run

```sh
make -s bench-build-baseline
make -s bench-build-fork-vulkan
make -s bench-validate-matrix
make -s bench-prepare-models
make -s bench-run-hardware
make -s bench-report
```

The requested Qwen tags are stored in the existing model store, defaulting to
`/mnt/team512/.ollama/models`. `bench-prepare-models` downloads only missing
tags into that store. Set `OLLAMA_BENCH_MODEL_STORE` to use another store or
`OLLAMA_BENCH_MODELS` to select a comma-separated list of tags. The default
matrix has three alternating repetitions and an 8K context;
`OLLAMA_BENCH_REPEATS` and `OLLAMA_BENCH_CONTEXT` can change those values.

The matrix records upstream defaults, fork automatic defaults, Flash Attention
on/off, q8_0 KV cache, a 512 MiB fit margin, CPU MoE placement for detected MoE
models, MTP draft depths for models advertising MTP metadata, and a combined
configuration. It rotates variant and workload order between repetitions.
Results are saved as JSON Lines under `benchmarks/results/`; the report and SVG
chart are generated from that same result file. `bench-report` regenerates the
latest report and chart without rerunning inference.

Metrics include prefill and generation throughput, first-token and total
latency, model-load duration, correctness checks, runner RAM PSS, VRAM use,
GPU-busy samples, minimum system memory available, swap-in/out page activity,
and an estimated prompt-cache hit rate based on the initial long-context request
and one identical repeat. A cold run means a fresh Ollama
process and unloaded model; the host page cache is not flushed.
Correctness checks validate JSON, Python syntax/signature, a retrieval marker,
and minimum prose length. They are focused regression checks, not a complete
quality evaluation.

The pinned llama.cpp `b11232` already enables memory fit by default, including
automatic CPU MoE placement when needed. It supports `--cpu-moe` and
`--n-cpu-moe`, but not `--moe-cache-mib` or `--moe-cache-cpu-share`. Ollama
already requests Flash Attention `auto` on supported backends. The benchmark
matrix measures these existing behaviors against the isolated overrides before
any additional default is selected.
