# Qwen3.5 2B on the RX 6600 XT, 23 December 2026

**Q4_K_M** was the only variant above 120 tok/s on all three median text rates. It retained every passing Q8 check but missed eight of twelve reasoning questions. Use these results for throughput decisions. They provide little evidence about general reasoning or autonomous desktop use.

![Median decode speed by workload in tokens per second](decode.svg)

| Quant | Code tok/s | JSON tok/s | Prose tok/s | Basic | Reasoning | Screens | Peak additional VRAM MiB | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8_0 | 93.14 | 90.73 | 94.36 | 9/9 | 3/12 | 2/3 | 2433 | 2807 |
| Q6_K | 114.54 | 110.88 | 115.85 | 9/9 | 3/12 | 3/3 | 2054 | 2365 |
| Q5_K_M | 121.37 | 118.04 | 122.71 | 9/9 | 3/12 | 3/3 | 1922 | 2281 |
| Q4_K_M | 130.92 | 127.52 | 132.35 | 9/9 | 4/12 | 3/3 | 1781 | 2139 |

Median times in coding / JSON / prose order.

| Quant | First token ms | Wall time s | Speed vs Q8 |
|---|---|---|---|
| Q8_0 | 121.31 / 120.59 / 344.40 | 0.71 / 0.34 / 1.70 | +0.0% / +0.0% / +0.0% |
| Q6_K | 112.24 / 110.21 / 285.82 | 0.59 / 0.29 / 1.39 | +23.0% / +22.2% / +22.8% |
| Q5_K_M | 110.90 / 106.22 / 265.43 | 0.56 / 0.28 / 1.31 | +30.3% / +30.1% / +30.0% |
| Q4_K_M | 102.96 / 99.62 / 247.26 | 0.52 / 0.26 / 1.21 | +40.6% / +40.5% / +40.3% |

## Method and limits

The run lasted 12 min 43 s, including downloads and calibration. RustingStrata v1.8.8 used Vulkan RADV NAVI23, Mesa 26.1.6, an 8,192-token context, temperature zero, seed 42 and thinking disabled. All 16 launches logged RADV and calibration. Device activity peaked at 99% for each variant. The memory figures come from sampled process RSS and device-wide VRAM increases across text and vision launches. Other programs can affect the GPU readings.

Each variant ran the first three [prompts](../../prompts.json) three times in rotating order after warmup. Decode speed divides completion tokens minus one by the first-to-last visible streaming interval. Short outputs and batching can bias this estimate. [All 96 measurements](measurements.jsonl) omit response bodies. Times are seconds in JSONL and speed is tok/s.

Basic checks cover Python syntax and signature, exact JSON and prose length. Reasoning uses one exact integer answer per question. Screens use one keyword check each for a queue action, route counts and conflicting turn instructions. The images are private. Matching keywords does not establish the validity of a design critique. The Q4 variant alone counted the three distinct permutations of AAB correctly. All four missed 17 × 24 − 36.

Q8 used the existing local GGUF. The other files came from [Unsloth at the recorded revision](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/f6d5376be1edb4d416d56da11e5397a961aca8ae). Calibration ran separately per file. These numbers compare the tested files and settings together.

## NOCA router check

With Q8, a synthetic solid-red image received the expected answer in 0.74 s. The arithmetic reply failed the exact answer check in 0.38 s. Both requests reached the model through the local NOCA router. This test did not control desktop applications.
