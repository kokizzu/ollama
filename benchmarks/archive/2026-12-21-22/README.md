# RX 6600 XT results, 21–22 December 2026

The [five-model comparison](shortlist.md) covers speed, memory and correctness at 8,192 tokens. The [Qwen3.5 2B engine comparison](rustingstrata.md) uses a separate warm streaming test and includes all 27 text timings.

Gemma 4 E4B completed the December 21 comparison. Qwen3.5 4B MTP returned incomplete streams in both builds, so the surviving timings cannot establish a winner for that model. The original LFM3 run failed to load. Use the recovery run for its timings.

| Run | Models | Sessions | Measurements | Evidence |
|---|---|---:|---:|---|
| [21 Dec 03:11 SGT](rx6600xt-20261221T031108+0800.md) | gemma4:e4b-it-q4_K_M, qwen3.5:4b-mtp-q4_K_M | 12 | 42 | [JSONL](rx6600xt-20261221T031108+0800.jsonl) · [SVG](rx6600xt-20261221T031108+0800.svg) |
| [22 Dec 09:18 SGT](rx6600xt-20261222T091821+0800.md) | qwen3.5:0.8b | 6 | 30 | [JSONL](rx6600xt-20261222T091821+0800.jsonl) · [SVG](rx6600xt-20261222T091821+0800.svg) |
| [22 Dec 09:25 SGT](rx6600xt-20261222T092523+0800.md) | qwen3-vl:2b | 6 | 30 | [JSONL](rx6600xt-20261222T092523+0800.jsonl) · [SVG](rx6600xt-20261222T092523+0800.svg) |
| [22 Dec 09:44 SGT](rx6600xt-20261222T094430+0800.md) | qwen3.5:2b | 6 | 30 | [JSONL](rx6600xt-20261222T094430+0800.jsonl) · [SVG](rx6600xt-20261222T094430+0800.svg) |
| [LFM3 load failure](rx6600xt-20261222T095459+0800.md) | lfm3:1.7b | 6 | 0 | [JSONL](rx6600xt-20261222T095459+0800.jsonl) · [SVG](rx6600xt-20261222T095459+0800.svg) |
| [22 Dec 09:55 SGT](rx6600xt-20261222T095508+0800.md) | nanbeige/Nanbeige4.3-3B:q4_k_m | 6 | 30 | [JSONL](rx6600xt-20261222T095508+0800.jsonl) · [SVG](rx6600xt-20261222T095508+0800.svg) |
| [LFM3 recovery](rx6600xt-20261222T102053+0800.md) | lfm3:1.7b | 6 | 30 | [JSONL](rx6600xt-20261222T102053+0800.jsonl) · [SVG](rx6600xt-20261222T102053+0800.svg) |

The JSONL files omit machine paths and runner log excerpts. The tables and SVGs were regenerated with the repository benchmark harness. Session counts include failures. Measurement counts include refusal probes. The harness records checkout revisions at run time. Prebuilt binaries can differ, as detailed in the shortlist.
