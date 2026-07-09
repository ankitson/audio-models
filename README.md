# audio-models

ASR inference server using NVIDIA's Parakeet models via `parakeet-rs` (ONNX Runtime, CUDA).

## Models

| Model | Type | Languages | VRAM | Latency |
|---|---|---|---|---|
| **Nemotron 3.5** | Streaming, cache-aware | 40 locales | ~2200 MiB | ~1-3s |
| **Parakeet CTC v2** | Offline CTC | English only | ~2200 MiB | ~0.3-0.6s |

## Server

Rust HTTP server at `nemotron-asr-server/` — axum multipart endpoint `POST /v1/audio/transcriptions` (OpenAI-compatible). Lazy-loads models on first request, routes by model ID.

## Stack ranking (on RTX 2070 Super 8GB)

| Rank | Stack | Round-trip accuracy | Notes |
|---|---|---|---|
| 1 | Kokoro TTS → Whisper STT (speaches) | 3/4 exact match | Best overall, fits VRAM |
| 2 | Pocket TTS → Qwen3-ASR (audiocpp) | 3/4 exact match | Fastest STT, weaker TTS |
| 3 | Nemotron 3.5 (nemotron-asr) | N/A (STT only) | Multilingual, streaming |
| 4 | Parakeet CTC (nemotron-asr) | N/A (STT only) | Fastest, worst accent accuracy |

## Quick start

```bash
# Rebuild server binary
cd nemotron-asr-server && cargo build --release

# Build and start container
docker compose -f /path/to/docker-compose.yml up -d nemotron-asr

# Test
curl http://127.0.0.1:8802/health
```

See `benchmark-data/` for latest test results and `docs/NOTES.md` for detailed setup.
