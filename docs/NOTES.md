# Audio Stack Integration Notes

## Overview

The devserver stack provides a full local voice/AI pipeline integrating:

- **bifrost** — OpenAI/Anthropic-compatible LLM gateway
- **speaches** — Whisper STT + Kokoro TTS (CUDA)
- **audiocpp** — ggml-based audio engine (Qwen3 ASR/TTS, Chatterbox, Silero VAD)
- **Open WebUI** — voice-chat frontend chaining STT → LLM → TTS
- **nemotron-asr** — parakeet-rs ONNX Runtime server (Nemotron 3.5 + Parakeet CTC)

## VRAM Budget (RTX 2070 SUPER, 8 GB)

| Service | VRAM | Notes |
|---|---|---|
| Desktop/host processes | ~2.1 GB | cosmic, sunshine, ollama |
| **speaches** (Whisper Turbo) | ~1.9 GB | float16, unloads after 300s idle |
| **speaches** (Kokoro ONNX) | ~0.7 GB | TTS model, loaded on demand |
| **audiocpp** (ggml CUDA scratch) | ~5.1 GB | Allocated at process start |
| audiocpp (Qwen3-ASR 0.6B) | ~2.8 GB | Weights + inference |
| audiocpp (Qwen3-TTS 0.6B) | ~4.3 GB | Weights + attention scratch |
| audiocpp (PocketTTS 100M) | ~1.3 GB | Very lightweight TTS |
| audiocpp (PocketTTS + Qwen3-ASR) | ~4.1 GB | Both fit: PocketTTS 0.3GB + ASR ~2.8GB + scratch |

**Key constraint:** audiocpp's ggml CUDA backend pre-allocates ~5 GB scratch buffer.
For larger models (Qwen3-TTS 0.6B), total exceeds 8 GB.
PocketTTS (100M params) is lightweight enough to coexist with Qwen3-ASR.

**Workaround:** Run either speaches OR audiocpp at a time, not both.
Within audiocpp, PocketTTS + Qwen3-ASR can coexist; Qwen3-TTS must run solo.

## Test Results (2026-07-08)

### TTS Latency (Kokoro-82M via speaches)

| Path | Round 1 | Round 2 | Round 3 | Avg |
|---|---|---|---|---|
| Direct (speaches) | 0.19s | 0.15s | 0.14s | **0.16s** |
| Via bifrost | 0.14s | 0.14s | 0.14s | **0.14s** |

Bifrost adds ~0–50ms overhead (within noise). Both produce valid MP3 output
(MPEG ADTS layer III, 64 kbps, 24 kHz, mono).

### STT Latency (Whisper Turbo via speaches)

| Path | Round 1 | Round 2 | Round 3 | Avg |
|---|---|---|---|---|
| Direct (speaches) | 0.62s | 0.60s | 0.59s | **0.60s** |
| Via bifrost | 0.57s | 0.56s | 0.57s | **0.57s** |

Transcription accuracy on LibriSpeech test-clean: "Concord returned to its
place amidst the tents." (exact match, all models).

### VRAM Utilization

speaches starts at ~2.1 GB baseline, loads Whisper → ~3.8 GB, loads Kokoro → ~4.5 GB.
Both unload sequentially (stt_model_ttl=300s, tts_model_ttl=300s).

### Bifrost Overhead

- TTS: < 0.05s added (noise level)
- STT: < 0.05s added (noise level)

Bifrost adds measurable but negligible latency. The main benefit (centralized
auth, model routing, logging) is free.

### Conversation Simulation (TTS→STT→TTS→STT, 4 rounds)

| Round | TTS Latency | STT Latency | Transcript |
|---|---|---|---|
| 1 | 0.41s | 0.60s | "Testing the full audio round trip through Bifrost and speech" |
| 2 | 0.37s | 0.59s | "Testing the full audio round trip through Bifrost and speech" |
| 3 | 0.29s | 0.64s | "Testing the Full Audio Round Trip Through Bifrost and Speech" |
| 4 | 0.24s | 0.59s | "Testing the full audio round trip through Bifrost and speech" |

All rounds passed with high accuracy (minor capitalization differences).
TTS speeds up as model stays warm in memory.

### Full Latency Matrix (3-run average, warmed)

| Provider | STT (cold) | STT (warm) | TTS (cold) | TTS (warm) | VRAM |
|---|---|---|---|---|---|
| speaches (Whisper Turbo + Kokoro 82M) | 4.28s | 0.57s | 2.11s | 0.78s | 4427 MiB |
| audiocpp (Qwen3-ASR 0.6B) | 3.57s | 0.25s | N/A | N/A | 4962 MiB |
| audiocpp (Qwen3-TTS 0.6B) | N/A | N/A | 11.99s | 0.60s | 6368 MiB |
| audiocpp (PocketTTS 100M) | N/A | N/A | ~2s | ~0.5s | 3374 MiB |

### Indian English ASR Accuracy (Nexdata dataset, 5 samples)

| File | Ground Truth | Whisper Turbo | Qwen3-ASR |
|---|---|---|---|
| G0009S1001 | After I finish up here... | ✓ exact | ✓ exact |
| G0009S5398 | zero five five one... | ✗ → "055 1782 501" | ✓ exact |
| G00849S4374 | Repeat The Song Please | ✓ (case diff) | ✓ (case diff) |
| G0407S2309 | Replay the song Still Ain't Bound | ✗ → "Still and Bound" | ✗ → "Still and Bound" |
| G0650S3361 | Play that song again and again | ✓ (period added) | ✓ (period added) |

**Key findings:**
- Qwen3-ASR significantly better at isolated digit sequences (✓ exact vs ✗ collapsed to phone number)
- Both models comparable on natural sentences
- Both struggle with song/album title boundaries vs punctuation
- Neither model gets capitalization perfectly (minor, expected)

---

# Latest Status (2026-07-08)

## Provider Matrix

| Provider | STT | TTS | VAD | VRAM (loaded) | Fits alongside |
|---|---|---|---|---|---|---|
| **speaches** (Whisper Turbo + Kokoro 82M) | ✅ ~0.6s | ✅ ~0.8s | — | 4.4 GB | Runs solo |
| **audiocpp** (Qwen3-ASR 0.6B) | ✅ ~0.25s | — | — | 5.0 GB | PocketTTS |
| **audiocpp** (Qwen3-TTS 0.6B) | — | ✅ ~0.6s (needs voice_ref+ref_text) | — | 6.4 GB | Must run solo |
| **audiocpp** (PocketTTS 100M) | — | ✅ ~0.5s (voice_id=alba) | — | 3.4 GB | Qwen3-ASR |
| **audiocpp** (Silero VAD) | — | — | ✅ | negligible | Any |
| **speaches** (STT + TTS simultaneous) | ✅ ~0.6s | ✅ ~0.8s | — | 4.4 GB | Both models coexist |
| **nemotron-asr** (Nemotron 3.5 streaming) | ✅ ~1.8s | — | — | ~2.2 GB | Solo, or alongside another small service |
| **nemotron-asr** (Parakeet CTC v2) | ✅ ~0.4s | — | — | ~2.2 GB | Same container as Nemotron |

## VRAM Reality (8 GB total, ~2.1 GB baseline)

| Configuration | VRAM Use | Works? | Notes |
|---|---|---|---|---|---|
| speaches STT + TTS | ~4.4 GB | ✅ Both fit | Simultaneous, tested |
| audiocpp Qwen3-ASR + PocketTTS | **~5.6 GB** | **✅ Both fit** | **Verified: TTS→STT roundtrip exact match** |
| audiocpp Qwen3-ASR only | ~5.0 GB | ✅ | |
| audiocpp PocketTTS only | ~3.4 GB | ✅ | |
| audiocpp Qwen3-TTS only | ~6.4 GB | ✅ Solo | |
| audiocpp Qwen3-ASR + Qwen3-TTS | ~9.3 GB | ❌ OOM | Exceeds 8 GB |
| speaches + audiocpp (any) | >8 GB | ❌ OOM | Shared GPU contention |
| nemotron-asr (Nemotron 3.5) | ~2.2 GB | ✅ | ONNX Runtime, efficient |
| nemotron-asr (Parakeet CTC) | ~2.2 GB | ✅ | Same container, loaded lazily |

## Key Findings

1. **PocketTTS is the VRAM king** — 100M params, ~1.3 GB loaded, fits alongside Qwen3-ASR
2. **Qwen3-ASR beats Whisper on digits** — Indian English test: got exact "zero five five one seven eight two five zero one" vs Whisper's "055 1782 501"
3. **Bifrost adds < 50ms overhead** — essentially free; TTS both ~0.4s, STT both ~0.6s
4. **VRAM rules everything** — on 8 GB you run EITHER speaches OR audiocpp, not both
5. **`voice: "alloy"` preset** — critical fix for bifrost to work with audiocpp TTS
6. **PocketTTS needs `voice_id`** (built-in "alba") while Qwen3-TTS needs `voice_ref`+`reference_text`
7. **Cold start matters** — first request 3-12s (model load), subsequent requests 0.25-0.8s
8. **nemotron-asr uses 1/2 the VRAM of Whisper** — 2.2 GB vs 4.4 GB, ONNX is more memory-efficient than PyTorch/CTranslate2

## Recommended Default Configuration

For voice chat via Open WebUI with speaches running:
- STT: `speaches/deepdml/faster-whisper-large-v3-turbo-ct2`
- TTS: `speaches/speaches-ai/Kokoro-82M-v1.0-ONNX` (voice: af_heart)

For batch ASR with audiocpp (when speaches is stopped):
- STT: `audiocpp/qwen3-asr` (better digit accuracy)
- TTS: `audiocpp/pocket-tts` (lightweight, or qwen3-tts for quality)

## Provider Configuration

### bifrost → speaches (STT + TTS)

- STT model: `speaches/deepdml/faster-whisper-large-v3-turbo-ct2`
- TTS model: `speaches/speaches-ai/Kokoro-82M-v1.0-ONNX`
- TTS voice: `af_heart` (female, American English)

The model alias `tts-1 → speaches-ai/Kokoro-82M-v1.0-ONNX` exists in speaches
but NOT in bifrost. Always use the full model ID with provider prefix.

### bifrost → audiocpp (STT only on 8 GB)

- STT: `audiocpp/qwen3-asr` (Qwen3-ASR-0.6B, multilingual)
- TTS: not viable on RTX 2070 SUPER (VRAM OOM)

Compiled model loaders in this checkout:
- `qwen3_asr` ✅
- `qwen3_tts` (needs voice ref, two ~VoiceCloning~ not zero-shot)
- `chatterbox` (also needs voice ref)
- `pocket_tts` (gated HF repo, needs approval)
- `silero_vad` ✅ (bundled asset)
- `citrinet_asr` (English only, no model downloaded)

Models NOT compiled (commented out in registry):
- `parakeet_tdt`
- `kokoro_tts`
- `moss_tts`
- `higgs_tts`

### Virtual Keys (VKs) in bifrost

The VK system controls which models each API key can access.
`.secret.env` contains `VK=sk-bf-...` (the `dev` VK).

To add providers/models to a VK, update the `governance_virtual_key_provider_configs`
table in `volumes/bifrost/config.db`, or use the bifrost Web UI at
http://127.0.0.1:8090 (admin interface) → Virtual Keys.

The `dev` VK was updated to allow `["*"]` for audiocpp and speaches providers.
Models with provider prefixes (e.g., `speaches/...`) must be explicitly named
or covered by `["*"]`.

## Nemotron-asr Server

Replaced the original Python/NeMo shim with a Rust HTTP server using
`parakeet-rs` (ONNX Runtime CUDA). Serves two models from a single container:

| Model ID | Type | Latency | Accuracy (Indian-accent avg) |
|---|---|---|---|
| `nemotron-asr/nvidia/nemotron-3.5-asr-streaming-0.6b` | Nemotron 3.5 streaming, multilingual (40 locales) | ~1.8s | Best |
| `nemotron-asr/parakeet-ctc-0.6b` | Parakeet CTC v2, English-only | ~0.4s | Worse on accent |

Source: `/projects/audio-models/`
Dockerfile context: `/projects/audio-models`
Image: `ankit/nemotron-asr:latest`
Models mounted from: `/mnt/store-ext4/models/{nemotron-onnx,parakeet-ctc-onnx}`

To rebuild:
```bash
cd /projects/audio-models/nemotron-asr-server && cargo build --release
docker compose build nemotron-asr
docker compose up -d nemotron-asr
```

Test with:
```bash
curl -X POST http://127.0.0.1:8802/v1/audio/transcriptions \
  -F "file=@test.wav" -F "model=nemotron-asr/nvidia/nemotron-3.5-asr-streaming-0.6b"
```

## Test Script

`tools/audio_bench.py` is a reusable benchmark suite:

```bash
# Full test matrix
VK=$(grep VK .secret.env | cut -d= -f2) uv run --with httpx python tools/audio_bench.py --all --output results.json

# Latency comparison (direct vs bifrost)
VK=$(grep VK .secret.env | cut -d= -f2) uv run --with httpx python tools/audio_bench.py --latency-compare

# Conversation simulation (3 rounds, speaches both ways)
VK=$(grep VK .secret.env | cut -d= -f2) uv run --with httpx python tools/audio_bench.py \
    --tts speaches/speaches-ai/Kokoro-82M-v1.0-ONNX \
    --stt speaches/deepdml/faster-whisper-large-v3-turbo-ct2 \
    --conversation-rounds 3
```

## GPU-Free Operation

- speaches can run on CPU (set `WHISPER__INFERENCE_DEVICE=cpu`)
- Kokoro TTS also runs on CPU (it uses ONNX, not CUDA)


