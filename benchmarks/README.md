# Local Vulkan optimization benchmarks

## Recorded RX 6600 XT results

- [December 23 Qwen3.5 2B quantization comparison](archive/2026-12-23/README.md)
  covers four RustingStrata variants, 96 measurements and a NOCA router check.
- [December 21–22 archive](archive/2026-12-21-22/README.md) includes the
  Gemma 4 E4B and Qwen3.5 4B MTP comparison, individual trials and charts.
- [Five models below 4B](archive/2026-12-21-22/shortlist.md) compares speed,
  memory and correctness at 8,192 tokens. The advertised context limits
  were not tested.
- [RustingStrata and Ollama](archive/2026-12-21-22/rustingstrata.md) compares
  Qwen3.5 2B Q8_0 with and without the vision projector.

## Running the benchmarks

These scripts compare the frozen upstream build with this checkout on the
machine running the tests. They use a private Ollama server on a temporary
localhost port and never stop or replace the installed Ollama service.

The current synchronized comparison uses the unmodified official
`ollama/ollama` main snapshot `8a71c43b48a2f3adc89651b62d0ee95060f08cea` and
the current published fork `main` HEAD. Each report records the exact fork
commit. Both builds use llama.cpp `b13494`. The harness reads the baseline
commit from the verified `source.commit` marker so reports identify the binary
that was actually built.
Set `OLLAMA_BENCH_BUILD_ROOT` to keep CMake outputs off the checkout filesystem;
the value must be supplied to both build and run commands.

For example, with build outputs and models on `/mnt/team512`:

```sh
export OLLAMA_BENCH_BUILD_ROOT=/mnt/team512/.ollama/bench-builds
make -s bench-build-baseline
make -s bench-build-fork-vulkan
make -s bench-validate-matrix
make -s bench-run-remaining-models
```

## Run

```sh
make -s bench-build-baseline
make -s bench-build-fork-vulkan
make -s bench-validate-matrix
make -s bench-prepare-models
make -s bench-run-hardware
make -s bench-report
make -s bench-final-report
make -s bench-open-final-report
make -s bench-run-remaining-models
```

The selected model tags are stored in the existing model store, defaulting to
`/mnt/team512/.ollama/models`. `bench-prepare-models` downloads only missing
tags into that store. Set `OLLAMA_BENCH_MODEL_STORE` to use another store or
`OLLAMA_BENCH_MODELS` to select a comma-separated list of tags. The default
matrix has three alternating repetitions and an 8K context;
`OLLAMA_BENCH_REPEATS` and `OLLAMA_BENCH_CONTEXT` can change those values.
Set `OLLAMA_BENCH_VARIANTS` to a comma-separated list to run a focused subset;
unknown names are rejected instead of silently skipped.

The matrix records upstream defaults, fork automatic defaults, Flash Attention
on/off, q8_0 KV cache, a 512 MiB fit margin, CPU MoE placement for detected MoE
models, MTP draft depths for embedded MTP metadata or a draft sidecar in the
local model manifest, and a combined configuration. Sidecar detection follows
the model tag through `OLLAMA_MODELS/manifests`; MTP variants include depths 1,
2, 4, 8, an explicit opt-out, and a q8_0-plus-MTP-2 combination. It rotates
variant and workload order between repetitions.
Results are saved as JSON Lines under `benchmarks/results/`; the report and SVG
chart are generated from that same result file. `bench-report` regenerates the
latest report and chart without rerunning inference.

Focused optimization sweeps should include `upstream-default` and
`fork-automatic` alongside the tested settings. Their results provide paired
controls under the same model, context, prompt order, and three-repeat run.
Combine disjoint per-model sweep files with:

```sh
make -s bench-merge-report \
  OLLAMA_BENCH_RESULT_FILES='benchmarks/results/sweep-a.jsonl benchmarks/results/sweep-b.jsonl' \
  OLLAMA_BENCH_MERGED_RESULTS=benchmarks/results/rx6600xt-final.jsonl
```

The merge target checks baseline commit, fork commit, llama.cpp version,
repeat count, context, and model overlap. It rejects overlapping model runs so
optimization rows cannot be compared with an unpaired upstream control. The
generated report includes cold and warm generation, throughput and latency
deltas, VRAM/RAM changes, correctness coverage, cache estimates, GPU checks, and
the repeatability gate used to select automatic defaults.

`bench-final-report` regenerates the RX 6600 XT decision report and one
per-model workload heatmap from the selected recorded JSONL files. It uses only
qwen3:1.7b rows from the initial full matrix; the corrected qwen3:30b and
qwen3.5 runs supersede that matrix's other model rows. The target verifies the
model manifests before generating the report.
`bench-open-final-report` opens that report in VSCodium.

`bench-run-remaining-models` compares the selected local model tags using
upstream and fork defaults, three alternating repeats, and an 8K context. The
current set covers Qwen3 1.7B and 30B, Qwen3.5 4B MTP and 9B, MiMo 9B, and
Gemma4 E4B. It includes coding, JSON, prose, long-context retrieval, and a
benign policy-discussion refusal probe. The report records the
model-advertised context window when available. The refusal probe only measures
response vs refusal for that prompt; it is not a general claim that a model is
uncensored.

Use `bench-plan-remaining-models-schedule` to preview the one-time overnight
run, `bench-schedule-remaining-models` to queue it, and
`bench-verify-remaining-models-schedule` to check the local user timer.
Use `bench-diagnose-remaining-models-schedule` to inspect a scheduled unit's
service result and user journal after it runs.

The harness reads each model's thinking capabilities from `/api/show`. It uses
`think=false` when supported and otherwise preserves the model's advertised
default; correctness checks inspect answer content separately from the thinking
field. qwen3:30b uses 2,048 output tokens for coding, JSON, and prose because
diagnostics showed that its 1,024-token coding cap was entirely consumed by
reasoning. Its long-context cap is 512 tokens; other models use prompt-file caps.

`make -s bench-diagnose-correctness` reruns all four focused 30B workloads and
saves the synthetic answers plus runner flags to a separate JSONL diagnostic
file. It does not update the full-matrix report.

Metrics include prefill and generation throughput, first-token and total
latency, model-load duration, correctness checks, runner RAM PSS, VRAM use,
GPU-busy samples, minimum system memory available, swap-in/out page activity,
and an estimated prompt-cache hit rate based on the initial long-context request
and one identical repeat; Ollama's API does not expose exact cached-token counts,
so this is an indirect estimate. Cache probes allow an empty visible answer so
thinking tokens do not turn a completed probe into a session failure. The RAM
sampler includes runner processes spawned from Go worker threads; host available
memory and swap I/O are recorded separately. A cold run means a fresh Ollama
process and unloaded model; the host page cache is not flushed.
Correctness checks validate JSON, Python syntax/signature, a retrieval marker,
and minimum prose length. They are focused regression checks, not a complete
quality evaluation.

The pinned llama.cpp `b13494` already enables memory fit by default, including
automatic CPU MoE placement when needed. It supports `--cpu-moe` and
`--n-cpu-moe`, but not `--moe-cache-mib` or `--moe-cache-cpu-share`. Ollama
already requests Flash Attention `auto` on supported backends. The benchmark
matrix measures these existing behaviors against the isolated overrides before
any additional default is selected.

## Recorded RX 6600 XT results (2026-12-20)

The seven-model comparison used the upstream `ollama/ollama` baseline at
`8a71c43b48a2f3adc89651b62d0ee95060f08cea`, pinned llama.cpp `b13494`, Vulkan
through RADV, three alternating repeats, and an 8K context. It covers Qwen3
1.7B/30B, Qwen3.5 4B MTP/9B, MiMo 9B, Gemma4 E4B, and LFM3 1.7B. Per-model results,
correctness checks, memory, context, rejected variants, and reproduction
commands are in `benchmarks/results/rx6600xt-20261220-final.md`; its raw merged
JSONL and SVG chart are beside it. The source JSONL sweeps retain the exact
fork commit for each run.

The benchmark-qualified profiles now default on when the model and detected
hardware match. The 4.2B Qwen3.5 MTP profile uses q8_0 K/V plus draft depth 2.
The 8–10.5B Qwen3.5-family profile, including MiMo 9B's `qwen35` architecture,
uses q8_0 K/V plus a 512 MiB llama.cpp fit target. Both require one Vulkan GPU
with 7–16 GiB total VRAM, at least 5.75 GiB free, and context at or below 8K;
explicit user settings take precedence. `OLLAMA_AUTO_OPTIMIZATIONS=0` opts out.

| Model | Automatic profile | Generation change vs upstream (coding / JSON / long context / prose) | Peak VRAM | Core checks |
|---|---|---:|---:|---|
| `qwen3.5:4b-mtp-q4_K_M` | q8_0 KV + MTP depth 2 | +19.1% / +5.6% / +18.8% / +29.9% | 6,591 MiB | 3/3 each |
| `qwen3.5:9b-q4_K_M` | q8_0 KV + fit target 512 | +186.0% / +196.8% / +213.8% / +205.5% | 8,011 MiB | 3/3 each |
| `mimo-v2.6:9b-q4_K_M` | q8_0 KV + fit target 512 | +100.8% / +93.7% / +88.0% / +82.8% | 7,597 MiB | 3/3 each |
| `lfm3:1.7b` | no LFM3-specific profile | -2.6% / -10.6% / -0.4% / +0.2% | 4,420 MiB | 3/3 each |

The automatic-profile validations are recorded separately in
`benchmarks/results/rx6600xt-20261220T164840+0800.md` and
`benchmarks/results/rx6600xt-20261220T171214+0800.md`, with matching JSONL
inputs and SVG charts. All 18 validation sessions completed with Vulkan
offload, positive GPU activity, and passing core workload checks. The matrix
uses focused output checks, not a broad model-quality evaluation; the neutral
refusal probe does not establish general uncensored behavior.

LFM3 is a strong small-model option for tool and agent work. On this GPU it
generated 112/108/111/125 tokens/s for coding/JSON/long-context/prose, about
35%/44%/68%/96% faster than the Qwen3.5 4B automatic profile, while using
2,171 MiB less peak VRAM. It passed the same five focused checks 3/3; this is
not a full quality evaluation. Liquid AI's report gives LFM3 a 49.37 unweighted
mean over 29 scores versus Qwen3.5 9B's 47.24, with LFM3 strongest in agents,
tool use, and instruction following. It trails Qwen on agentic coding and
long-context retrieval. Those scores are from the model maker's BF16/vLLM
evaluation and are not an independent reproduction ([technical report](https://arxiv.org/html/2612.00514#S7)).
The same-hardware LFM3 run, including raw results and chart, is in
`benchmarks/results/rx6600xt-20261220T174355+0800.md` and adjacent files.

The other tested variants did not qualify: smaller Qwen3 and Gemma4 showed no
repeatable core-workload gain; Qwen3 30B CPU-MoE/fit variants were slower and
produced substantial swap I/O; Flash Attention off caused CPU fallback in
some runs. The pinned llama.cpp supports `--cpu-moe` and `--n-cpu-moe`, but not
`--moe-cache-mib` or `--moe-cache-cpu-share`. ROCm was unavailable on this host.

Regenerate the combined seven-model report and SVG from the four source sweeps
with:

```sh
make -s bench-merge-report \
  OLLAMA_BENCH_RESULT_FILES='benchmarks/results/rx6600xt-20261220T121511+0800.jsonl benchmarks/results/rx6600xt-20261220T131150+0800.jsonl benchmarks/results/rx6600xt-20261220T154358+0800.jsonl benchmarks/results/rx6600xt-20261220T174355+0800.jsonl' \
  OLLAMA_BENCH_MERGED_RESULTS='benchmarks/results/rx6600xt-20261220-final.jsonl'
```
