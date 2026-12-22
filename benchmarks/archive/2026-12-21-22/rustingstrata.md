# Qwen3.5 2B · RustingStrata and Ollama · 22 December 2026

RustingStrata averaged 90.9 decode tok/s in its synthetic test (89.4–93.1). Prefill averaged 2,306.8 tok/s. Three repetitions, 128 prompt and 128 generated tokens, 2,048 context. No 200 tok/s decode result.

## Warm text at 8,192 context

Three server launches per configuration, one warmup each and rotating prompts. Median generation tok/s uses (completion tokens − 1) divided by seconds from first to last visible stream chunk. End tokens and batching can bias short replies. VRAM is peak increase since launch across the GPU sampled every 100 ms.

| Engine | Code | JSON | Prose | Median wall time (s) in same order | Peak Δ VRAM (MiB) | Checks |
|---|---:|---:|---:|---|---:|---:|
| RustingStrata text | 91.48 | 87.29 | 91.88 | 0.724 / 0.354 / 1.745 | 2436 | 9/9 |
| Ollama default | 25.44 | 26.51 | 23.08 | 2.572 / 1.14 / 5.704 | 2428 | 9/9 |
| Ollama text only | 56.61 | 56.58 | 43.14 | 1.16 / 0.511 / 3.063 | 2181 | 9/9 |

Ollama loaded 14/25 layers in each default run. A separate temporary manifest without the projector loaded 25, 23 and 24 layers. RustingStrata placed the text weights on Vulkan. Placement and API differences contribute to the gap. Checks cover Python syntax and signature, JSON values and prose length.

## StackTako image test

Same 360×640 setup image and projector, 150-token cap. A targeted prompt asked which turn instructions conflicted. RustingStrata used a 512-token chunk. Ollama offloaded 13/25 layers. Both hit the cap.

**rsvision** · 2.905 s · 89.89 tok/s · first token 1.246 s

**ollvision** · 7.662 s · 23.14 tok/s · first token 1.222 s

Ollama quoted “Red moves next” and the Blue-first setup correctly. RustingStrata cited the slogan instead. One image cannot establish general vision quality.

## Repeat procedure

Vulkan RADV NAVI23 reported AMD Radeon RX 6600, Mesa 26.1.6, about 4.7 GiB already occupied. Existing Q8_0 weights differ from the Q4 fine-tune tested on RTX 3060. The Ollama fork used its Vulkan build. RustingStrata [v1.8.8](https://github.com/RustingStudio/RustingStrata/releases/tag/v1.8.8) verified SHA-256 29ebeda2ac23c122c3dbc9648c5ecfd8fccdf5950664607124f4d0e8878be391.

Set BLOBS to the directory containing the two files named by SHA-256.

    MODEL="$BLOBS"/sha256-e8bf47d40c5ba68baf8f3e503ee36710da6e8641cb0a670a508cff5b3f0cfbf7
    PROJECTOR="$BLOBS"/sha256-5ddf560e34046fd958b2576324f2a9b57d70f297afe6526958d60a23f3bfc20b
    rustingstrata bench --gpu --backend vulkan --model "$MODEL" --ctx 2048 --pp 128 --tg 128 --reps 3
    rustingstrata serve --gpu --backend vulkan --model "$MODEL" --ctx 8192 --temp 0 --think false --cache-ram 0 --mmproj none

For vision replace --mmproj none with --mmproj "$PROJECTOR" --chunk 512. Use the first three prompts and caps in [benchmarks/prompts.json](../../prompts.json) with seed 42, temperature 0, no JSON mode, thinking disabled. Alternate servers with rotated prompts and stream /v1/chat/completions for RustingStrata (rs) or /api/chat for Ollama (oll, olltext).

| Run | Workload | Tokens | tok/s | First token (s) | Wall (s) |
|---|---|---:|---:|---:|---:|
| rs1 | coding | 55 | 92.25 | 0.123 | 0.718 |
| rs1 | json | 20 | 88.14 | 0.12 | 0.344 |
| rs1 | prose | 128 | 91.88 | 0.354 | 1.745 |
| rs2 | json | 20 | 87.29 | 0.126 | 0.354 |
| rs2 | prose | 128 | 92.32 | 0.351 | 1.738 |
| rs2 | coding | 55 | 91.48 | 0.124 | 0.724 |
| rs3 | prose | 128 | 91.79 | 0.361 | 1.758 |
| rs3 | coding | 55 | 90.97 | 0.128 | 0.733 |
| rs3 | json | 20 | 86.86 | 0.127 | 0.36 |
| oll1 | coding | 56 | 27.34 | 0.4 | 2.447 |
| oll1 | json | 21 | 24.82 | 0.319 | 1.173 |
| oll1 | prose | 128 | 22.86 | 0.223 | 5.777 |
| oll2 | json | 21 | 27.6 | 0.371 | 1.132 |
| oll2 | prose | 128 | 23.08 | 0.202 | 5.704 |
| oll2 | coding | 56 | 22.99 | 0.409 | 2.854 |
| oll3 | prose | 128 | 24.75 | 0.211 | 5.343 |
| oll3 | coding | 56 | 25.44 | 0.37 | 2.572 |
| oll3 | json | 21 | 26.51 | 0.348 | 1.14 |
| olltext1 | coding | 56 | 72.08 | 0.128 | 0.905 |
| olltext1 | json | 21 | 61.16 | 0.121 | 0.463 |
| olltext1 | prose | 128 | 69.25 | 0.111 | 1.945 |
| olltext2 | json | 21 | 49.79 | 0.223 | 0.644 |
| olltext2 | prose | 128 | 39.99 | 0.146 | 3.322 |
| olltext2 | coding | 56 | 46.85 | 0.167 | 1.363 |
| olltext3 | prose | 128 | 43.14 | 0.119 | 3.063 |
| olltext3 | coding | 56 | 56.61 | 0.173 | 1.16 |
| olltext3 | json | 21 | 56.58 | 0.14 | 0.511 |
