# Compatibility log

One row per tested combination. Host: MSI EdgeExpert, GB10 (sm_121), driver 580.178.04.

| Date       | llama.cpp ref (commit) | CUDA image | Archs | Model                         | Result | Notes |
|------------|------------------------|------------|-------|-------------------------------|--------|-------|
| 2026-11-14 | v1.0.0 (b1b770d)       | 13.0.3     | 121   | — (build + device check)      | ✅     | build ~2.5 min; `CUDA0: NVIDIA GB10` listed |
| 2026-11-14 | v1.0.0 (b1b770d)       | 13.0.3     | 121   | bge-m3 Q8_0 (ggml-org)        | ✅     | 1024 dims, L2-normalized, GGUF `pooling_type=2` (CLS) |
| 2026-11-14 | v1.0.0 (b1b770d)       | 13.0.3     | 121   | Gemma 4 26B-A4B Q4_K_M (bartowski) | ✅ | pp512 3167 t/s, tg128 69.8 t/s; @16k depth: pp 2568, tg 60.5; server ~65 t/s |
| 2026-11-15 | v1.0.0 (b1b770d)       | 13.0.3     | 121   | Qwen3.8-27B Q4_K_M (bartowski), dense | ✅ | pp512 905 t/s, tg128 11.6 t/s; @16k depth: pp 736, tg 10.7; server ~10.5 t/s, **with MTP (`--spec-type draft-mtp`) 27–45 t/s**, see below |

## Memory (projected device memory, `llama-fit-params`, 1 slot, flash-attn on)

| Model / setting                          | Memory   |
|------------------------------------------|----------|
| Gemma 4 26B-A4B Q4_K_M, ctx 64k, KV f16  | 18.4 GB  |
| Gemma 4 26B-A4B Q4_K_M, ctx 128k, KV f16 | 19.8 GB  |
| Gemma 4 26B-A4B Q4_K_M, ctx 128k, KV q8_0| 18.5 GB  |
| Qwen3.8-27B Q4_K_M, ctx 64k, KV f16 (nvidia-smi, after requests) | 20.4 GB |
| Qwen3.8-27B Q4_K_M, ctx 64k, KV f16, MTP n-max 4 | 21.7 GB |
| Qwen3.8-27B Q4_K_M, ctx 64k, KV q8_0, MTP n-max 4 | 20.0 GB |
| bge-m3 Q8_0, ctx/batch 8192 (measured via nvidia-smi after a 7.5k-token request) | ~0.95 GB |

## Qwen3.8-27B: MTP speculative decoding (server, temp 0, thinking off, 1 slot)

| Setting                     | Code prompt (768 tok) | Prose prompt (~450 tok) | Draft acceptance code / prose |
|-----------------------------|----------------------:|------------------------:|------------------------------:|
| no speculation              | 10.5 t/s | 10.5 t/s | – |
| `draft-mtp`, n-max 2        | 26.9 t/s | 22.1 t/s | 93% / 67% |
| `draft-mtp`, n-max 4        | 36.6 t/s | 27.3 t/s | 88% / 56% |
| `draft-mtp`, n-max 8        | 45.0 t/s | 24.0 t/s | 69% / 31% |
| `draft-mtp`, n-max 4, KV q8_0 | 40.0 t/s | 28.0 t/s | 86% / 53% |

n-max 4 is the default in `compose.qwen.yaml`: best balance; 8 only pays off on very predictable output.
Larger micro-batches do not help prefill on GB10: pp8192 at `-ub` 512 / 2048 / 4096 = 860 / 833 / 778 t/s.

## Gemma 4 26B-A4B: parallel slots (server, 2026-11-28, temp 0, thinking off, ~930 output tokens)

Each setting gives every slot 64k context (`CHAT_CTX = CHAT_PARALLEL × 65536`). Memory via `nvidia-smi`.
Tool: `scripts/bench.py` from vllm-inkling-2-mini (`enable_thinking: false`), median tok/s per request / aggregate.

| Slots × ctx | Memory | 1 request | 2 parallel | 4 parallel | 8 parallel |
|-------------|-------:|----------:|-----------:|-----------:|-----------:|
| 1 × 64k | 18.2 GB | 61.5 / 60.8 | – | – | – |
| 2 × 64k | 19.8 GB | 62.1 / 61.8 | 47.4 / 88.5 | – | – |
| **4 × 64k** (new default) | 23.0 GB | 60.0 / 59.9 | 46.5 / 87.4 | 31.5 / **112.3** | – |
| 8 × 64k | 29.3 GB | 62.6 / 62.7 | – | 31.2 / 110.5 | 20.1 / **145.1** |

- More slots cost only memory (~1.6 GB per extra 64k slot), not single-request speed.
- Aggregate scales 61 → 88 → 112 → 145 tok/s at 1 / 2 / 4 / 8 concurrent requests (2.4× at 8).
- Default changed from 1 slot × 64k (`.env` before: 2 slots × 32k) to **4 slots × 64k**.

## Findings / gotchas

- **`--ctx-size` is split evenly across `--parallel` slots** (`kv_unified = 'false'` in this build):
  `CHAT_CTX=65536` with `CHAT_PARALLEL=2` gives each request only 32k (`n_ctx_slot = 32768` in the log).
  Scale `*_CTX` with `*_PARALLEL` to keep the per-request context.
- **Gemma 4 thinks by default**: output goes to `reasoning_content` first. Give enough `max_tokens`
  or disable per request with `"chat_template_kwargs": {"enable_thinking": false}`.
- **Qwen3.8-27B** (arch `qwen35`): hybrid attention, only 16 of 64 layers keep a KV cache → long context is cheap.
  Native context 262k; no YaRN needed below that. Thinks by default like Gemma 4 (same `enable_thinking` switch).
  Without `--spec-type draft-mtp` the log warns `unused tensor blk.64.nextn.*`: that is the MTP head, harmless.
- **llama-server rejects `--opt=value`** (v1.0.0): pass option and value as separate argv items.
- `--embeddings` server forces `n_batch = n_ubatch`; set both to the max input length (8192 for bge-m3).
- Version string shows `1.0.0-dev (build 1)` because of the shallow clone; `BUILD_INFO` in the image has the real ref/commit.
- `llama-embedding` example binary is not in the image (`LLAMA_BUILD_EXAMPLES=OFF`); use `llama-server --embeddings`.
- CPU backend picked at runtime on GB10: `libggml-cpu-armv8.6_2.so`.
- Docker Hub pulls are flaky on this network (TLS handshake timeouts) → `make pull` retries.
