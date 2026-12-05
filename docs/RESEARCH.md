# PickleEngine research notes

Goal: one engine for Qwen4-35B-A3B on an RTX 5090 that has the best of every engine we measured:
qwengine's code/SVG decode, Basalt's prefill and prose speed, and the best ideas from Strata and llama.cpp.

## Measured on this RTX 5090 (2026-12-05, greedy, single stream, LACT "serve" memory profile)

Speeds in tok/s. Same prompts for every row (bench/bench.py). Refusals: XSTest 250 safe prompts, thinking off.

| Engine | Model | SVG | Code gen | Chat | Prose | Prefill | QA | Code | Refused |
|---|---|---|---|---|---|---|---|---|---|
| Basalt | Stock | 953 | 792 | 467 | 401 | 17,346 | 20/20 | 4/5 | 43 |
| Basalt | Kitani | 958 | 790 | 436 | 402 | 17,447 | 19/20 | 4/5 | 6 |
| Basalt | OpenUncensored | 896 | 738 | 431 | 396 | 16,992 | 20/20 | 4/5 | 0 |
| qwengine | satellitedown | 1,176 | 947 | 478 | 413 | 13,083 | 20/20 | 5/5 | 3 |
| qwengine | Stock | 1,123 | 992 | 501 | 305 | 12,687 | 20/20 | 5/5 | 48 |
| qwengine | Kitani | 1,247 | 1,017 | 465 | 239 | 12,857 | 20/20 | 5/5 | - |
| qwengine | OpenUncensored | **1,278** | **1,034** | 407 | 304 | 11,873 | 20/20 | 5/5 | **0** |

From the internet (not measured here): llama.cpp Q4 GGUF ~140-250 decode, ~4-6.4k prefill;
Strata 0.2.26-27 ~250-450 decode, ~1.1-2.1k prefill.

## Best value per metric = the target

| Metric | Best | Where |
|---|---|---|
| SVG | 1,278 | qwengine + OpenUncensored |
| Code gen | 1,034 | qwengine + OpenUncensored |
| Chat | 501 | qwengine + stock (Basalt 467-480) |
| Prose | 413 | qwengine + satellitedown (Basalt ~400) |
| Prefill | 17,447 | Basalt (qwengine ~12-13k) |

## Known differences to investigate

- Prefill: Basalt ~17k vs qwengine ~12-13k tok/s. Compare their prefill paths (chunk size, GEMM kernels for
  NVFP4 experts at large T, attention/DeltaNet chunked scan, PLE gather). Basalt source: ~/Work/basalt-test/src.
- Prose/chat: Basalt decodes prose ~30% faster than qwengine with OpenUncensored. Likely speculation policy
  (DFlash2 vs MTP choice per step, draft length, acceptance-aware switching) and T=1 step latency.
- qwengine wins structured output (SVG/code): DFlash2 block drafting + prompt lookup, CUDA graphs T=1..8.
- Drafter acceptance per pack differs (OpenUncensored lower on chat/prose): a drafter tuned on the edited model,
  or adaptive draft length, may recover it.
- Strata: GGUF, MTP, looped transformer; llama.cpp: mature kernels, flash attention. Mine them for ideas only.

## Sources
- qwengine (base of PickleEngine, Apache-2.0): https://github.com/satellitedown/qwengine
- Basalt (MIT): https://github.com/jesdga95/basalt, local checkout ~/Work/basalt-test/src
- Strata: https://github.com/Niko1221/Strata ; llama.cpp: https://github.com/ggml-org/llama.cpp

## Machine 2 baseline (aidator, RTX 5090, no LACT profile)
svg 1287, codegen 1054, chat 460, prose 406, prefill 14889, QA 20/20, code 5/5. Benchmarks now run there by default (bench/pickle-bench).
