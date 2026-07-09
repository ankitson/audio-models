#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "httpx",
# ]
# ///

"""
Audio Stack Benchmark Suite
============================
Tests TTS, STT, and round-trip performance across all provider/model
combinations that fit in VRAM, with and without Bifrost proxying.

Usage:
    # Full matrix (all combos that fit in VRAM)
    uv run python tools/audio_bench.py --all

    # Specific test
    uv run python tools/audio_bench.py --tts speaches/speaches-ai/Kokoro-82M-v1.0-ONNX \
        --stt speaches/deepdml/faster-whisper-large-v3-turbo-ct2 \
        --conversation-rounds 3

    # Just Indian-accent ASR comparison
    uv run python tools/audio_bench.py --asr-accent

    # Compare direct vs bifrost latency
    uv run python tools/audio_bench.py --latency-compare
"""

import argparse
import json
import os
import subprocess
import sys
import time
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ── Configuration ──────────────────────────────────────────────────────────

BIFROST_URL = os.environ.get("BIFROST_URL", "http://127.0.0.1:8090")
SPEACHES_URL = os.environ.get("SPEACHES_URL", "http://127.0.0.1:8800")
AUDIOCPP_URL = os.environ.get("AUDIOCPP_URL", "http://127.0.0.1:8801")
VK = os.environ.get("VK", "")

LIBRI_SPEECH = (
    "/projects/external-repo/audio.cpp/assets/asr_validation/"
    "librispeech/librispeech_test_clean_6930-75918-0000.wav"
)

INDIAN_ACCENT_URL = "https://huggingface.co/datasets/openslr/librispeech_asr/raw/main/test-clean/6930/75918/6930-75918-0000.wav"  # placeholder

VOICE_REF = "/projects/external-repo/audio.cpp/assets/resources/sample.wav"

TTS_TEST_TEXT = (
    "Hello, this is a benchmark of the local audio stack, "
    "running on a NVIDIA RTX 2070 Super GPU."
)

# Provider / model definitions
PROVIDERS: dict[str, dict[str, Any]] = {
    "speaches": {
        "base_url": SPEACHES_URL,
        "direct": SPEACHES_URL,
        "bifrost": f"{BIFROST_URL}/openai/v1",
        "models": {
            "tts": {
                "kokoro": {
                    "id": "speaches-ai/Kokoro-82M-v1.0-ONNX",
                    "bifrost_id": "speaches/speaches-ai/Kokoro-82M-v1.0-ONNX",
                },
            },
            "stt": {
                "whisper-turbo": {
                    "id": "deepdml/faster-whisper-large-v3-turbo-ct2",
                    "bifrost_id": "speaches/deepdml/faster-whisper-large-v3-turbo-ct2",
                },
            },
        },
    },
    "audiocpp": {
        "base_url": AUDIOCPP_URL,
        "direct": AUDIOCPP_URL,
        "bifrost": f"{BIFROST_URL}/openai/v1",
        "models": {
            "tts": {
                "qwen3-tts-0.6b": {
                    "id": "qwen3-tts",
                    "bifrost_id": "audiocpp/qwen3-tts",
                    "requires_voice_ref": True,
                },
                "pocket-tts": {
                    "id": "pocket-tts",
                    "bifrost_id": "audiocpp/pocket-tts",
                    "requires_voice_ref": True,
                },
            },
            "stt": {
                "qwen3-asr": {
                    "id": "qwen3-asr",
                    "bifrost_id": "audiocpp/qwen3-asr",
                },
            },
            "vad": {
                "silero": {
                    "id": "silero-vad",
                    "bifrost_id": "audiocpp/silero-vad",
                },
            },
        },
    },
}


def load_vk():
    """Load VK from env or .secret.env."""
    vk = os.environ.get("VK", "")
    if not vk:
        secret_env = Path(__file__).resolve().parent.parent / ".secret.env"
        if secret_env.exists():
            with open(secret_env) as f:
                for line in f:
                    if line.startswith("VK="):
                        vk = line.strip()[3:].strip('"\'')
                        break
    return vk


def get_nvidia_smi():
    """Query VRAM usage from nvidia-smi."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu,utilization.memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=5,
        )
        parts = result.stdout.strip().split(",")
        if len(parts) >= 2:
            return int(parts[0].strip()), int(parts[1].strip())
    except Exception:
        pass
    return None, None


async def vram_sample():
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return info.used // 1024 // 1024, info.total // 1024 // 1024
    except (ImportError, Exception):
        return get_nvidia_smi()
    return None, None


def _api_url(endpoint_url: str, resource: str) -> str:
    """Build the full API URL. If endpoint_url already contains /v1 or /v1/ at the end,
    append just /{resource}. Otherwise append /v1/{resource}."""
    url = endpoint_url.rstrip("/")
    # Check if the URL already has a /v1-like API version prefix
    if url.endswith("/v1") or "/v1/" in url:
        return f"{url}/{resource}"
    return f"{url}/v1/{resource}"


def tts_request(endpoint_url: str, model: str, input_text: str,
                 api_key: str = "", voice: str = "af_heart",
                 voice_ref: str | None = None) -> tuple[int, float, bytes | str]:
    """Send a TTS request. Returns (status_code, latency_seconds, audio_or_error)."""
    import httpx

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body: dict[str, Any] = {
        "model": model,
        "input": input_text,
        "voice": voice,
    }
    if voice_ref:
        body["voice_ref"] = voice_ref

    start = time.time()
    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                _api_url(endpoint_url, "audio/speech"),
                headers=headers, json=body,
            )
            elapsed = time.time() - start
            if resp.status_code == 200:
                return resp.status_code, elapsed, resp.content
            return resp.status_code, elapsed, resp.text
    except Exception as e:
        elapsed = time.time() - start
        return 0, elapsed, str(e)


def stt_request(endpoint_url: str, model: str, audio_path: str,
                api_key: str = "") -> tuple[int, float, str]:
    """Send an STT request. Returns (status_code, latency_seconds, transcript_or_error)."""
    import httpx

    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    start = time.time()
    try:
        with open(audio_path, "rb") as f:
            files = {"file": (os.path.basename(audio_path), f, "audio/wav")}
            data = {"model": model}
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(
                    _api_url(endpoint_url, "audio/transcriptions"),
                    headers=headers, data=data, files=files,
                )
                elapsed = time.time() - start
                if resp.status_code == 200:
                    result = resp.json()
                    return resp.status_code, elapsed, result.get("text", "")
                return resp.status_code, elapsed, resp.text
    except Exception as e:
        elapsed = time.time() - start
        return 0, elapsed, str(e)


def run_single_bench(provider: str, model: str, task: str,
                     api_key: str, vram_before: tuple | None,
                     direct_url: str | None = None) -> dict:
    """Benchmark a single TTS or STT call."""
    result: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "task": task,
        "vram_before": vram_before,
    }

    # Direct path
    if direct_url:
        d_vram_before = get_nvidia_smi()
        if task == "tts":
            status, lat, data = tts_request(direct_url, model, TTS_TEST_TEXT,
                                            voice_ref=VOICE_REF if "audiocpp" in provider else None)
            result["direct"] = {
                "status": status,
                "latency": round(lat, 3),
                "size": len(data) if isinstance(data, bytes) else 0,
                "ok": status == 200,
            }
        else:
            status, lat, text = stt_request(direct_url, model, LIBRI_SPEECH)
            result["direct"] = {
                "status": status,
                "latency": round(lat, 3),
                "text": text[:100] if isinstance(text, str) else "",
                "ok": status == 200,
            }
        result["vram_after_direct"] = get_nvidia_smi()
    else:
        result["direct"] = None

    # Bifrost path
    b_vram_before = get_nvidia_smi()
    if task == "tts":
        status, lat, data = tts_request(f"{BIFROST_URL}/openai/v1", model, TTS_TEST_TEXT, api_key=api_key)
        result["bifrost"] = {
            "status": status,
            "latency": round(lat, 3),
            "size": len(data) if isinstance(data, bytes) else 0,
            "ok": status == 200,
        }
    else:
        status, lat, text = stt_request(f"{BIFROST_URL}/openai/v1", model, LIBRI_SPEECH, api_key=api_key)
        result["bifrost"] = {
            "status": status,
            "latency": round(lat, 3),
            "text": text[:100] if isinstance(text, str) else "",
            "ok": status == 200,
        }
    result["vram_after_bifrost"] = get_nvidia_smi()

    return result


def run_conversation_round(tts_provider: str, tts_model: str,
                           stt_provider: str, stt_model: str,
                           api_key: str, round_num: int,
                           input_text: str) -> dict:
    """Single round: TTS → save audio → STT → transcript."""
    result: dict[str, Any] = {"round": round_num, "input": input_text}

    # TTS
    tts_url = f"{BIFROST_URL}/openai/v1"
    vram_before = get_nvidia_smi()
    status, lat, audio = tts_request(tts_url, tts_model, input_text, api_key=api_key)
    result["tts"] = {"status": status, "latency": round(lat, 3), "ok": status == 200}
    result["vram_after_tts"] = get_nvidia_smi()

    if status != 200:
        result["stt"] = {"status": -1, "error": str(audio)[:200]}
        return result

    # Save to temp file
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = tmp.name
    try:
        with open(tmp_path, "wb") as f:
            f.write(audio if isinstance(audio, bytes) else b"")

        # STT
        stt_url = f"{BIFROST_URL}/openai/v1"
        status, lat, transcript = stt_request(stt_url, stt_model, tmp_path, api_key=api_key)
        result["stt"] = {
            "status": status,
            "latency": round(lat, 3),
            "transcript": transcript[:200] if isinstance(transcript, str) else str(transcript)[:200],
            "ok": status == 200,
        }
        result["vram_after_stt"] = get_nvidia_smi()
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    return result


def format_vram(mb: int | None) -> str:
    if mb is None:
        return "N/A"
    return f"{mb} MiB"


def print_bench_result(res: dict):
    """Pretty-print a benchmark result."""
    print(f"\n  {'─' * 50}")
    print(f"  Provider:  {res['provider']}")
    print(f"  Model:     {res['model']}")
    print(f"  Task:      {res['task']}")
    if res.get("direct"):
        d = res["direct"]
        color = "✓" if d["ok"] else "✗"
        print(f"  Direct:    {color} {d['status']} in {d.get('latency', '?')}s")
    if res.get("bifrost"):
        b = res["bifrost"]
        color = "✓" if b["ok"] else "✗"
        print(f"  Bifrost:   {color} {b['status']} in {b.get('latency', '?')}s")
    if res.get("vram_before"):
        print(f"  VRAM:      {format_vram(res['vram_before'][0])} → {format_vram(res.get('vram_after_direct', [None])[0])} → {format_vram(res.get('vram_after_bifrost', [None])[0])}")


def print_conversation_round(res: dict):
    print(f"\n  ── Round {res['round']} ──")
    print(f"  Input text:  {res['input'][:60]}...")
    t = res.get("tts", {})
    s = res.get("stt", {})
    print(f"  TTS:    {'✓' if t.get('ok') else '✗'} {t.get('latency', '?')}s")
    print(f"  STT:    {'✓' if s.get('ok') else '✗'} {s.get('latency', '?')}s → \"{s.get('transcript', '?')[:60]}\"")


def cmd_all(api_key: str):
    """Run the full test matrix."""
    import platform
    print(f"\n{'=' * 60}")
    print(f"  Audio Stack Benchmark Suite")
    print(f"  Host:      {platform.node()}")
    print(f"  GPU:       {get_nvidia_smi()}")
    print(f"  Bifrost:   {BIFROST_URL}")
    print(f"  Speaches:  {SPEACHES_URL}")
    print(f"  audiocpp:  {AUDIOCPP_URL}")
    print(f"{'=' * 60}\n")

    # VRAM baseline
    vram = get_nvidia_smi()
    print(f"  Baseline VRAM: {format_vram(vram[0])} / {format_vram(vram[1])}\n")

    results: list[dict] = []

    # ── 1. TTS benchmarks ──
    print(f"\n{'=' * 60}")
    print("  1. TTS BENCHMARKS")
    print(f"{'=' * 60}")
    for prov_name, prov in PROVIDERS.items():
        if "tts" not in prov.get("models", {}):
            continue
        for model_name, model_def in prov["models"]["tts"].items():
            print(f"\n  Testing TTS: {prov_name}/{model_name}...")
            res = run_single_bench(prov_name, model_def["bifrost_id"], "tts", api_key, vram)
            print_bench_result(res)
            results.append(res)

    # ── 2. STT benchmarks ──
    print(f"\n{'=' * 60}")
    print("  2. STT BENCHMARKS")
    print(f"{'=' * 60}")
    for prov_name, prov in PROVIDERS.items():
        if "stt" not in prov.get("models", {}):
            continue
        for model_name, model_def in prov["models"]["stt"].items():
            print(f"\n  Testing STT: {prov_name}/{model_name}...")
            res = run_single_bench(prov_name, model_def["bifrost_id"], "stt", api_key, vram)
            print_bench_result(res)
            results.append(res)

    # ── 4. Conversation rounds ──
    print(f"\n{'=' * 60}")
    print("  3. CONVERSATION ROUNDS (TTS→STT→TTS→STT)")
    print(f"{'=' * 60}")

    # Test the working pair: speaches TTS + speaches STT (known to fit VRAM)
    print("\n  Combo: speaches/kokoro → speaches/whisper-turbo")
    texts = [
        "Hello, how are you doing today?",
        "That is great to hear. What can I help you with?",
        "I see. Let me think about that for a moment.",
        "Excellent question. Here is my answer.",
    ]
    for i, text in enumerate(texts):
        res = run_conversation_round(
            "speaches", "speaches/speaches-ai/Kokoro-82M-v1.0-ONNX",
            "speaches", "speaches/deepdml/faster-whisper-large-v3-turbo-ct2",
            api_key, i + 1, text,
        )
        print_conversation_round(res)
        results.append(res)

    # ── 5. Summary ──
    total = len(results)
    ok = sum(1 for r in results if r.get("bifrost", {}).get("ok") or r.get("tts", {}).get("ok"))
    print(f"\n{'=' * 60}")
    print(f"  SUMMARY: {ok}/{total} tests passed")
    print(f"{'=' * 60}\n")

    return results


def cmd_asr_accent(api_key: str):
    """Test ASR with Indian-accent audio.
    
    Tries to find or generate Indian-accent test audio, then transcribes
    with all available STT models to compare accuracy.
    """
    print(f"\n{'=' * 60}")
    print("  ASR Indian Accent Accuracy Test")
    print(f"{'=' * 60}")

    # Check if we have Indian-accent audio
    indian_audio = "/tmp/opencode/indian_accent_test.wav"
    if not os.path.exists(indian_audio):
        print("\n  No Indian-accent test audio found at /tmp/opencode/indian_accent_test.wav")
        print("  Create one with a few seconds of recorded speech.")
        print("  For now, running on standard LibriSpeech sample for reference.\n")
        indian_audio = LIBRI_SPEECH

    print(f"  Test audio: {indian_audio}")
    print(f"\n  {'Model':<45} {'Status':<8} {'Latency':<10} {'Transcript':<60}")
    print(f"  {'─' * 45} {'─' * 8} {'─' * 10} {'─' * 60}")

    for prov_name, prov in PROVIDERS.items():
        if "stt" not in prov.get("models", {}):
            continue
        for model_name, model_def in prov["models"]["stt"].items():
            mid = model_def["bifrost_id"]
            status, lat, text = stt_request(f"{BIFROST_URL}/openai/v1", mid,
                                             indian_audio, api_key=api_key)
            status_s = f"{'✓' if status == 200 else '✗'} {status}"
            lat_s = f"{lat:.2f}s" if lat else "N/A"
            print(f"  {mid:<45} {status_s:<8} {lat_s:<10} {text[:60]:<60}")


def cmd_latency_compare(api_key: str):
    """Compare direct service latency vs bifrost-proxied latency."""
    print(f"\n{'=' * 60}")
    print("  Latency Comparison: Direct vs Bifrost")
    print(f"{'=' * 60}\n")

    trials = 3
    for prov_name, prov in PROVIDERS.items():
        if prov_name != "speaches":
            continue  # Only speaches has both paths working

        # TTS
        for model_name, model_def in prov["models"]["tts"].items():
            direct_latencies = []
            bifrost_latencies = []
            for _ in range(trials):
                d_url = prov.get("direct", prov["base_url"])
                model_id = model_def["id"]
                _, lat, _ = tts_request(d_url, model_id, TTS_TEST_TEXT)
                direct_latencies.append(lat)

                bifrost_id = model_def["bifrost_id"]
                _, lat, _ = tts_request(f"{BIFROST_URL}/openai/v1", bifrost_id,
                                         TTS_TEST_TEXT, api_key=api_key)
                bifrost_latencies.append(lat)

            d_avg = sum(direct_latencies) / len(direct_latencies)
            b_avg = sum(bifrost_latencies) / len(bifrost_latencies)
            overhead = b_avg - d_avg
            print(f"  {prov_name}/{model_name} TTS:")
            print(f"    Direct:   {d_avg:.3f}s avg")
            print(f"    Bifrost:  {b_avg:.3f}s avg (Δ +{overhead:.3f}s)")
            print()

        # STT
        for model_name, model_def in prov["models"]["stt"].items():
            direct_latencies = []
            bifrost_latencies = []
            for _ in range(trials):
                d_url = prov.get("direct", prov["base_url"])
                model_id = model_def["id"]
                _, lat, _ = stt_request(d_url, model_id, LIBRI_SPEECH)
                direct_latencies.append(lat)

                bifrost_id = model_def["bifrost_id"]
                _, lat, _ = stt_request(f"{BIFROST_URL}/openai/v1", bifrost_id,
                                         LIBRI_SPEECH, api_key=api_key)
                bifrost_latencies.append(lat)

            d_avg = sum(direct_latencies) / len(direct_latencies)
            b_avg = sum(bifrost_latencies) / len(bifrost_latencies)
            overhead = b_avg - d_avg
            print(f"  {prov_name}/{model_name} STT:")
            print(f"    Direct:   {d_avg:.3f}s avg")
            print(f"    Bifrost:  {b_avg:.3f}s avg (Δ +{overhead:.3f}s)")
            print()


def main():
    parser = argparse.ArgumentParser(
        description="Audio Stack Benchmark Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--all", action="store_true", help="Run full test matrix")
    parser.add_argument("--tts", type=str, help="TTS model bifrost ID")
    parser.add_argument("--stt", type=str, help="STT model bifrost ID")
    parser.add_argument("--conversation-rounds", type=int, default=0,
                        help="Number of conversation rounds")
    parser.add_argument("--asr-accent", action="store_true",
                        help="Test ASR with Indian-accent audio")
    parser.add_argument("--latency-compare", action="store_true",
                        help="Compare direct vs bifrost latency")
    parser.add_argument("--output", type=str, help="JSON output file", default="")
    parser.add_argument("--input-text", type=str, default=TTS_TEST_TEXT,
                        help="Input text for conversation rounds")

    args = parser.parse_args()
    api_key = load_vk()

    if not api_key:
        print("Error: VK not configured. Set VK env or create .secret.env")
        sys.exit(1)

    results = []

    if args.all:
        results = cmd_all(api_key)
    elif args.asr_accent:
        cmd_asr_accent(api_key)
    elif args.latency_compare:
        cmd_latency_compare(api_key)
    elif args.tts and args.stt and args.conversation_rounds > 0:
        print(f"\n  Conversation Simulation")
        print(f"  TTS: {args.tts} | STT: {args.stt} | Rounds: {args.conversation_rounds}")
        for i in range(args.conversation_rounds):
            text = f"{args.input_text} (turn {i + 1})"
            # alternate TTS→STT between providers
            res = run_conversation_round(
                args.tts.split("/")[0], args.tts,
                args.stt.split("/")[0], args.stt,
                api_key, i + 1, text,
            )
            print_conversation_round(res)
            results.append(res)
    else:
        parser.print_help()

    if args.output and results:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n  Results written to {args.output}")


if __name__ == "__main__":
    main()
