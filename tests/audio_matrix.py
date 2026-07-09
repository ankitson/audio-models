#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "httpx",
# ]
# ///

"""
audio.cpp — Full Provider Test Matrix
=======================================
Drives the complete cross-product of STT×TTS×test-input×metric through every
provider combination, spinning providers up/down as VRAM allows.

All raw results are stored under data/<test-run-timestamp>/ organized by
provider combo and test case.

Usage:
    # List everything available
    uv run python tools/audio_matrix.py list

    # Run the full matrix (saves to data/<timestamp>/)
    uv run python tools/audio_matrix.py run

    # Run only certain combos (dry-run to see the plan first)
    uv run python tools/audio_matrix.py run --dry-run

    # Resume a previous run's incomplete tests
    uv run python tools/audio_matrix.py resume --dir data/2026-07-08T01-00-00/

    # Regenerate summary/aggregate from existing raw data
    uv run python tools/audio_matrix.py summarize --dir data/2026-07-08T01-00-00/
"""


import argparse
import csv
import glob
import httpx
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


# ═════════════════════════════════════════════════════════════════════════
# 1.  MODEL & PROVIDER REGISTRY
# ═════════════════════════════════════════════════════════════════════════

@dataclass
class SttModel:
    id: str               # model id as seen by the provider
    bifrost_id: str       # model id when routed through bifrost
    family: str           # "whisper" | "qwen3_asr"
    languages: str        # "mul" multilingual, "en" english-only
    provider: str         # "speaches" | "audiocpp"
    note: str = ""


@dataclass
class TtsModel:
    id: str
    bifrost_id: str
    family: str           # "kokoro" | "qwen3_tts" | "pocket_tts"
    provider: str
    voice: str            # default voice id
    requires_voice_ref: bool = False
    requires_ref_text: bool = False
    voice_ref_path: str = ""
    ref_text: str = ""
    note: str = ""


@dataclass
class TestInput:
    name: str
    text: str                # ground truth for ASR, or TTS input text
    audio_path: str = ""     # for ASR tests: path to WAV file
    category: str = ""       # "natural" | "digits" | "commands" | "song"
    expected_stt: str = ""   # exact expected transcript
    duration_sec: float = 0


@dataclass
class Metric:
    name: str
    unit: str
    description: str


@dataclass
class ProviderCombo:
    """A specific TTS+STT provider pair with lifecycle management."""
    name: str               # "speaches", "audiocpp", "audiocpp-heavy"
    tts_models: list[TtsModel]
    stt_models: list[SttModel]
    compose_service: str    # docker compose service name
    needs_cuda: bool = True
    # VRAM profile (MiB)
    vram_baseline: int = 2100
    vram_tss: int = 0      # TTS+STT loaded simultaneously
    vram_tts: int = 0      # TTS alone
    vram_stt: int = 0      # STT alone


# ── All STT models ──────────────────────────────────────────────────────

ALL_STT: list[SttModel] = [
    SttModel(
        id="deepdml/faster-whisper-large-v3-turbo-ct2",
        bifrost_id="speaches/deepdml/faster-whisper-large-v3-turbo-ct2",
        family="whisper", languages="mul", provider="speaches",
        note="Faster-Whisper large-v3 Turbo (CT2 quantized)"),
    SttModel(
        id="qwen3-asr",
        bifrost_id="audiocpp/qwen3-asr",
        family="qwen3_asr", languages="mul", provider="audiocpp",
        note="Qwen3-ASR 0.6B multilingual"),
    SttModel(
        id="nemotron-asr",
        bifrost_id="nemotron-asr/nvidia/nemotron-3.5-asr-streaming-0.6b",
        family="nemotron", languages="mul", provider="nemotron-asr",
        note="Nemotron 3.5 ASR 0.6B (NeMo) — built, needs GPU"),
    SttModel(
        id="parakeet-ctc-0.6b",
        bifrost_id="nemotron-asr/parakeet-ctc-0.6b",
        family="parakeet_ctc", languages="en", provider="nemotron-asr",
        note="Parakeet CTC 0.6B English-only (ONNX, fast offline)"),
]

# ── All TTS models ──────────────────────────────────────────────────────

ALL_TTS: list[TtsModel] = [
    TtsModel(
        id="speaches-ai/Kokoro-82M-v1.0-ONNX",
        bifrost_id="speaches/speaches-ai/Kokoro-82M-v1.0-ONNX",
        family="kokoro", provider="speaches", voice="af_heart",
        note="Kokoro-82M #1 TTS Arena"),
    TtsModel(
        id="qwen3-tts",
        bifrost_id="audiocpp/qwen3-tts",
        family="qwen3_tts", provider="audiocpp", voice="alloy",
        requires_voice_ref=True, requires_ref_text=True,
        voice_ref_path="/models/voice_ref.wav",
        ref_text="Some call me nature. Others call me Mother Nature.",
        note="Qwen3-TTS 0.6B Base (voice clone)"),
    TtsModel(
        id="pocket-tts",
        bifrost_id="audiocpp/pocket-tts",
        family="pocket_tts", provider="audiocpp", voice="alloy",
        note="PocketTTS 100M (lightweight, built-in alba voice)"),
]

# ── All test inputs ──────────────────────────────────────────────────────

TEST_INPUTS: list[TestInput] = [
    TestInput("librispeech-clean", "Concord returned to its place amidst the tents.",
              audio_path="/projects/external-repo/audio.cpp/assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0000.wav",
              category="natural", duration_sec=3.0),
    TestInput("indian-g0009s1001", "After I finish up here, we can talk about your training in Paris.",
              audio_path="/home/ankit/hroot/devserver/data/asr_tests/indian_english/G0009S1001.wav",
              category="natural", duration_sec=4.0,
              expected_stt="After I finish up here, we can talk about your training in Paris."),
    TestInput("indian-g0009s5398", "zero five five one seven eight two five zero one",
              audio_path="/home/ankit/hroot/devserver/data/asr_tests/indian_english/G0009S5398.wav",
              category="digits", duration_sec=3.0,
              expected_stt="zero five five one seven eight two five zero one"),
    TestInput("indian-g00849s4374", "Repeat The Song Please",
              audio_path="/home/ankit/hroot/devserver/data/asr_tests/indian_english/G00849S4374.wav",
              category="commands", duration_sec=2.0,
              expected_stt="Repeat The Song Please"),
    TestInput("indian-g0407s2309", "Replay the song Still Ain't Bound.",
              audio_path="/home/ankit/hroot/devserver/data/asr_tests/indian_english/G0407S2309.wav",
              category="song", duration_sec=2.5,
              expected_stt="Replay the song Still Ain't Bound."),
    TestInput("indian-g0650s3361", "Play that song again and again",
              audio_path="/home/ankit/hroot/devserver/data/asr_tests/indian_english/G0650S3361.wav",
              category="commands", duration_sec=2.0,
              expected_stt="Play that song again and again"),
    # Conversational TTS inputs (used in TTS→STT round-trips)
    TestInput("tts-prompt-1", "Hello, how are you doing today?",
              category="conversation"),
    TestInput("tts-prompt-2", "That is great to hear. What can I help you with?",
              category="conversation"),
    TestInput("tts-prompt-3", "I see. Let me think about that for a moment.",
              category="conversation"),
    TestInput("tts-prompt-4", "Excellent question. Here is my detailed answer.",
              category="conversation"),
]

# ── Metrics to measure ───────────────────────────────────────────────────

ALL_METRICS: list[Metric] = [
    Metric("status", "", "HTTP status code (200=ok, 500=error, etc.)"),
    Metric("latency_total", "s", "Wall-clock time for the full request (cold or warm)"),
    Metric("latency_model", "s", "Time reported by the model/proxy (excludes networking)"),
    Metric("vram_before", "MiB", "GPU memory used before the request"),
    Metric("vram_after", "MiB", "GPU memory used after the request"),
    Metric("vram_delta", "MiB", "vram_after - vram_before"),
    Metric("audio_size", "bytes", "Size of generated TTS audio (0 for STT)"),
    Metric("stt_wer", "%", "Word Error Rate vs ground truth (0=perfect)"),
    Metric("stt_exact_match", "bool", "Whether STT output matches ground truth exactly"),
    Metric("stt_cer", "%", "Character Error Rate"),
    Metric("audio_format", "", "RIFF WAV, MPEG ADTS, etc."),
    Metric("audio_sample_rate", "Hz", "Audio sample rate"),
    Metric("cold", "bool", "True if this was a cold-start (model loaded on this request)"),
]

# ── Provider combos (VRAM‑aware) ─────────────────────────────────────────

PROVIDER_COMBOS: list[ProviderCombo] = [
    ProviderCombo(
        name="speaches",
        tts_models=[m for m in ALL_TTS if m.provider == "speaches"],
        stt_models=[m for m in ALL_STT if m.provider == "speaches"],
        compose_service="speaches",
        vram_tts=2800, vram_stt=4000, vram_tss=4427),
    ProviderCombo(
        name="audiocpp",
        tts_models=[m for m in ALL_TTS if m.provider == "audiocpp"],
        stt_models=[m for m in ALL_STT if m.provider == "audiocpp"],
        compose_service="audiocpp",
        vram_tts=3374, vram_stt=4962, vram_tss=5612),
    ProviderCombo(
        name="nemotron-asr",
        tts_models=[],
        stt_models=[m for m in ALL_STT if m.provider == "nemotron-asr"],
        compose_service="nemotron-asr",
        needs_cuda=True,
        vram_baseline=1200, vram_stt=3500),
]


# ═════════════════════════════════════════════════════════════════════════
# 2.  HELPER: provider lifecycle
# ═════════════════════════════════════════════════════════════════════════

SERVICES_BASE = Path(__file__).resolve().parent.parent / "docker-compose.yml"


def _docker_compose(*args: str, capture: bool = True) -> tuple[int, str]:
    """Run docker compose with args."""
    cmd = ["docker", "compose", "-f", str(SERVICES_BASE), *args]
    r = subprocess.run(cmd, capture_output=capture, text=True, timeout=180)
    return r.returncode, r.stdout or ""


def ensure_provider(combo: ProviderCombo, other_combo: ProviderCombo | None = None) -> None:
    """Stop all other providers, start the requested one, wait for health."""
    # Stop all provider services first
    for c in PROVIDER_COMBOS:
        if c.name != combo.name:
            _docker_compose("stop", c.compose_service, capture=False)
    # Start the target
    _docker_compose("up", "-d", combo.compose_service, capture=False)
    # Wait for health
    time.sleep(15)
    # Verify
    health_url = {
        "speaches": "http://127.0.0.1:8800/health",
        "audiocpp": "http://127.0.0.1:8801/health",
        "nemotron-asr": "http://127.0.0.1:8802/health",
    }[combo.name]
    for _ in range(30):
        try:
            r = httpx.get(health_url, timeout=5)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f"Provider {combo.name} did not start within 60s")


def ensure_speaches_only():
    """Legacy: ensure only speaches is running."""
    for c in PROVIDER_COMBOS:
        if c.name == "audiocpp":
            _docker_compose("stop", c.compose_service, capture=False)
    _docker_compose("up", "-d", "speaches", capture=False)
    time.sleep(15)

def ensure_audiocpp_only():
    """Legacy: ensure only audiocpp is running."""
    for c in PROVIDER_COMBOS:
        if c.name == "speaches":
            _docker_compose("stop", c.compose_service, capture=False)
    _docker_compose("up", "-d", "audiocpp", capture=False)
    time.sleep(15)


# ═════════════════════════════════════════════════════════════════════════
# 3.  TEST HARNESS
# ═════════════════════════════════════════════════════════════════════════

class TestHarness:
    """Orchestrates test runs, saves raw results, handles provider switching."""

    def __init__(self, output_dir: str | Path, api_key: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.api_key = api_key
        self._nvidia_smi = shutil.which("nvidia-smi")
        self._results: list[dict] = []

    @property
    def bifrost_base(self) -> str:
        return "http://127.0.0.1:8090/openai/v1"

    # ── VRAM ──────────────────────────────────────────────────────

    def vram_mib(self) -> int | None:
        try:
            r = subprocess.run(
                [self._nvidia_smi,
                 "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            return int(r.stdout.strip())
        except Exception:
            return None

    # ── STT ────────────────────────────────────────────────────────

    def transcribe(self, model_id: str, audio_path: str,
                   warm: bool = False) -> dict[str, Any]:
        """Run a single STT request. Returns dict with all metrics."""
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        vram_before = self.vram_mib()
        for attempt in range(3):
            start = time.time()
            try:
                with open(audio_path, "rb") as f:
                    files = {"file": (os.path.basename(audio_path), f, "audio/wav")}
                    data = {"model": model_id}
                    with httpx.Client(timeout=300.0) as c:
                        resp = c.post(
                            f"{self.bifrost_base}/audio/transcriptions",
                            headers=headers, data=data, files=files,
                        )
                        lat = time.time() - start
                        if resp.status_code == 200:
                            result = resp.json()
                            transcript = result.get("text", "")
                        else:
                            transcript = f"ERROR {resp.status_code}: {resp.text[:200]}"
            except Exception as e:
                lat = time.time() - start
                transcript = f"EXCEPTION: {e}"
            if not transcript.startswith(("ERROR 502", "EXCEPTION")) or attempt == 2:
                break
            time.sleep(5 * (attempt + 1))
        vram_after = self.vram_mib()
        return {
            "status": 200 if transcript and not transcript.startswith(("ERROR", "EXCEPTION")) else 500,
            "latency": round(lat, 4),
            "transcript": transcript,
            "vram_before": vram_before,
            "vram_after": vram_after,
            "cold": not warm,
        }

    # ── TTS ────────────────────────────────────────────────────────

    def synthesize(self, model_id: str, input_text: str, voice: str,
                   voice_ref: str | None = None, ref_text: str | None = None,
                   warm: bool = False) -> dict[str, Any]:
        """Run a single TTS request. Returns dict with metrics."""
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        } if self.api_key else {"Content-Type": "application/json"}
        body: dict[str, Any] = {
            "model": model_id, "input": input_text, "voice": voice,
        }
        if voice_ref:
            body["voice_ref"] = voice_ref
        if ref_text:
            body["reference_text"] = ref_text

        vram_before = self.vram_mib()
        for attempt in range(3):
            start = time.time()
            try:
                with httpx.Client(timeout=300.0) as c:
                    resp = c.post(
                        f"{self.bifrost_base}/audio/speech",
                        headers=headers, json=body,
                    )
                    lat = time.time() - start
                    audio = resp.content
                    status = resp.status_code
                    if status != 200:
                        audio_str = resp.text[:200]
            except Exception as e:
                lat = time.time() - start
                status = 0
                audio = b""
                audio_str = f"EXCEPTION: {e}"
            if status == 200 or attempt == 2:
                break
            time.sleep(5 * (attempt + 1))
        vram_after = self.vram_mib()

        result: dict[str, Any] = {
            "status": status,
            "latency": round(lat, 4),
            "audio_bytes": audio if isinstance(audio, bytes) else b"",
            "vram_before": vram_before,
            "vram_after": vram_after,
            "cold": not warm,
        }
        if status != 200:
            result["error"] = str(audio_str if isinstance(audio, bytes) else audio)[:300]
        return result

    # ── Measure WER / CER ──────────────────────────────────────────

    @staticmethod
    def wer(reference: str, hypothesis: str) -> float:
        """Simple word error rate (0-100). Case-insensitive."""
        ref = reference.lower().split()
        hyp = hypothesis.lower().split()
        if not ref:
            return 0.0 if not hyp else 100.0
        # Levenshtein at word level
        n, m = len(ref), len(hyp)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n + 1): dp[i][0] = i
        for j in range(m + 1): dp[0][j] = j
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = 0 if ref[i - 1] == hyp[j - 1] else 1
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
        return min(round(dp[n][m] / n * 100, 1), 100.0)

    @staticmethod
    def cer(reference: str, hypothesis: str) -> float:
        """Character error rate (0-100). Case-insensitive."""
        r, h = reference.lower(), hypothesis.lower()
        if not r:
            return 0.0 if not h else 100.0
        n, m = len(r), len(h)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n + 1): dp[i][0] = i
        for j in range(m + 1): dp[0][j] = j
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = 0 if r[i - 1] == h[j - 1] else 1
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
        return min(round(dp[n][m] / n * 100, 1), 100.0)

    # ── Audio analysis ─────────────────────────────────────────────

    @staticmethod
    def audio_info(path: str) -> dict:
        """Use ffprobe or file to check audio format."""
        info: dict[str, Any] = {"format": "unknown", "sample_rate": 0, "channels": 0}
        try:
            r = subprocess.run(
                ["ffprobe", "-v", "quiet", "-print_format", "json",
                 "-show_format", "-show_streams", path],
                capture_output=True, text=True, timeout=10,
            )
            if r.returncode == 0:
                d = json.loads(r.stdout)
                info["format"] = d.get("format", {}).get("format_name", "")
                streams = d.get("streams", [])
                if streams:
                    info["sample_rate"] = int(streams[0].get("sample_rate", 0))
                    info["channels"] = int(streams[0].get("channels", 0))
                    info["duration"] = float(streams[0].get("duration", 0))
        except Exception:
            pass
        return info

    # ── Save raw result ────────────────────────────────────────────

    def save_result(self, result: dict, subdir: str, filename: str) -> Path:
        """Save to data/<run>/<subdir>/<filename>.json."""
        d = self.output_dir / subdir
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{filename}.json"
        # Separate audio bytes from metadata
        audio_bytes = result.pop("audio_bytes", None)
        result["_audio_size"] = len(audio_bytes) if audio_bytes else 0
        with open(path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        if audio_bytes and len(audio_bytes) > 44:
            audio_path = d / f"{filename}.wav"
            with open(audio_path, "wb") as f:
                f.write(audio_bytes if isinstance(audio_bytes, bytes) else b"")
            result["_audio_file"] = str(audio_path)
        result["_result_file"] = str(path)
        return path

    # ── Single round-trip: TTS → (save audio) → STT ────────────────

    def roundtrip(self, tts: TtsModel, stt: SttModel, test_input: TestInput,
                  warm: bool = False) -> dict[str, Any]:
        """Run TTS then STT on the generated audio. Returns combined result."""
        uid = uuid.uuid4().hex[:8]
        combo_dir = f"{tts.provider}_{stt.provider}/{tts.family}_{stt.family}"
        result: dict[str, Any] = {
            "test_name": test_input.name,
            "tts_model": tts.bifrost_id,
            "stt_model": stt.bifrost_id,
            "input_text": test_input.text,
            "expected_transcript": test_input.expected_stt or test_input.text,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        # TTS
        result["tts"] = self.synthesize(
            tts.bifrost_id, test_input.text, tts.voice,
            voice_ref=tts.voice_ref_path if tts.requires_voice_ref else None,
            ref_text=tts.ref_text if tts.requires_ref_text else None,
            warm=warm,
        )
        tts_audio = result["tts"].get("audio_bytes", b"")
        self.save_result(result["tts"], f"{combo_dir}/tts", f"{test_input.name}_{uid}")

        if result["tts"]["status"] != 200 or not tts_audio:
            result["stt"] = {"status": -1, "transcript": "NO_TTS_AUDIO"}
            result["wer"] = 100.0
            result["cer"] = 100.0
            result["exact_match"] = False
            return result

        # Save audio for STT
        audio_path = str(self.output_dir / f"{combo_dir}/audio/{test_input.name}_{uid}.wav")
        Path(audio_path).parent.mkdir(parents=True, exist_ok=True)

        if len(tts_audio) > 44:
            raw_path = audio_path.replace(".wav", ".raw")
            with open(raw_path, "wb") as f:
                f.write(tts_audio if isinstance(tts_audio, bytes) else b"")
            # Convert to 16kHz mono WAV (handles MP3 → WAV)
            subprocess.run(
                ["ffmpeg", "-y", "-i", raw_path,
                 "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                 audio_path],
                capture_output=True, timeout=30,
            )
            if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
                # If ffmpeg fails, try using the raw bytes as-is (might already be WAV)
                shutil.copy(raw_path, audio_path)

        # STT on generated audio
        result["stt"] = self.transcribe(stt.bifrost_id, audio_path, warm=warm)
        self.save_result(result["stt"], f"{combo_dir}/stt", f"{test_input.name}_{uid}")

        # Compute accuracy
        ref = result["expected_transcript"]
        hyp = result["stt"].get("transcript", "")
        if ref and hyp and not hyp.startswith(("ERROR", "EXCEPTION")):
            result["wer"] = self.wer(ref, hyp)
            result["cer"] = self.cer(ref, hyp)
            result["exact_match"] = ref.lower() == hyp.lower()
        else:
            result["wer"] = 100.0
            result["cer"] = 100.0
            result["exact_match"] = False

        return result


# ═════════════════════════════════════════════════════════════════════════
# 4.  REPORTING
# ═════════════════════════════════════════════════════════════════════════

def print_registry():
    """Print all known models, inputs, and metrics."""
    print("=" * 72)
    print("  AUDIO TEST MATRIX — Registry")
    print("=" * 72)

    print(f"\n  STT/ASR Models ({len(ALL_STT)}):")
    for m in ALL_STT:
        print(f"    {m.bifrost_id:<55} {m.family:<12} {m.provider:<12} {m.note}")
    print(f"\n  TTS Models ({len(ALL_TTS)}):")
    for m in ALL_TTS:
        ref = " [ref]" if m.requires_voice_ref else ""
        print(f"    {m.bifrost_id:<55} {m.family:<12} {m.provider:<12} voice={m.voice}{ref}  {m.note}")
    print(f"\n  Test Inputs ({len(TEST_INPUTS)}):")
    for t in TEST_INPUTS:
        audio = f" [{t.audio_path}]" if t.audio_path else ""
        exp = f" expected={t.expected_stt!r}" if t.expected_stt else ""
        print(f"    {t.name:<30} {t.category:<12} {t.text[:40]:40}{audio}{exp}")
    print(f"\n  Metrics ({len(ALL_METRICS)}):")
    for m in ALL_METRICS:
        print(f"    {m.name:<25} [{m.unit:<8}] {m.description}")
    print(f"\n  Provider Combos ({len(PROVIDER_COMBOS)}):")
    for p in PROVIDER_COMBOS:
        tts_ids = ", ".join(m.family for m in p.tts_models)
        stt_ids = ", ".join(m.family for m in p.stt_models)
        print(f"    {p.name:<12} TTS=({tts_ids}) STT=({stt_ids}) VRAM={p.vram_tss}MiB")
    print()


def plan_tests() -> list[dict]:
    """Generate the full test plan (all combos that fit VRAM)."""
    tests: list[dict] = []
    asr_inputs = [t for t in TEST_INPUTS if t.audio_path]
    tts_inputs = [t for t in TEST_INPUTS if t.category == "conversation"]

    for combo in PROVIDER_COMBOS:
        # STT-only tests (every ASR input × every STT model)
        for inp in asr_inputs:
            for stt in combo.stt_models:
                tests.append({
                    "type": "stt",
                    "provider": combo.name,
                    "stt": asdict(stt),
                    "input": asdict(inp),
                    "expected": inp.expected_stt or inp.text,
                })
        # TTS→STT round-trips (every TTS input × every TTS × every STT)
        for inp in tts_inputs:
            for tts in combo.tts_models:
                for stt in combo.stt_models:
                    tests.append({
                        "type": "roundtrip",
                        "provider": combo.name,
                        "tts": asdict(tts),
                        "stt": asdict(stt),
                        "input": asdict(inp),
                        "expected": inp.text,
                    })
        # TTS-only (measure latency, VRAM, audio quality)
        for tts in combo.tts_models:
            for inp in tts_inputs:
                tests.append({
                    "type": "tts",
                    "provider": combo.name,
                    "tts": asdict(tts),
                    "input": asdict(inp),
                })
    return tests


def generate_summary(results_dir: str | Path) -> str:
    """Aggregate raw per-test JSON files into a markdown summary."""
    results_dir = Path(results_dir)
    summary: list[str] = [
        f"# Test Summary — {results_dir.name}",
        f"Generated {datetime.now(timezone.utc).isoformat()}\n",
    ]
    # Find all result files
    result_files = sorted(results_dir.glob("**/*.json"))
    if not result_files:
        return "No results found.\n"

    rows: list[dict] = []
    for rf in result_files:
        try:
            with open(rf) as f:
                d = json.load(f)
            rows.append(d)
        except (json.JSONDecodeError, OSError):
            continue

    # Group by provider combo
    by_provider: dict[str, list] = defaultdict(list)
    for r in rows:
        key = r.get("tts_model", r.get("stt_model", "unknown")).split("/")[0]
        by_provider[key].append(r)

    for provider, prov_rows in sorted(by_provider.items()):
        if provider == "unknown":
            continue
        summary.append(f"\n## {provider}\n")
        stt_rows = [r for r in prov_rows if "stt" in r and "tts" not in r]
        tts_rows = [r for r in prov_rows if "tts" in r and "stt" not in r]
        rt_rows = [r for r in prov_rows if r.get("stt_model") and r.get("tts_model")]

        if stt_rows:
            summary.append("### STT (ASR)\n")
            summary.append("| Test | Model | Status | Latency | WER | VRAM Δ |\n")
            summary.append("|------|-------|--------|---------|-----|--------|\n")
            for r in stt_rows:
                s = r.get("stt", r)
                summary.append(
                    f"| {r.get('test_name','?')} | {r.get('stt_model','?')} "
                    f"| {s.get('status','?')} | {s.get('latency','?'):.3f}s "
                    f"| {r.get('wer','?'):.1f}% "
                    f"| {'+' if s.get('vram_after',0) and s.get('vram_before',0) else ''}"
                    f"{s.get('vram_after',0)-(s.get('vram_before',0) or 0) if s.get('vram_after') and s.get('vram_before') else '?'} MiB |\n"
                )

        if tts_rows:
            summary.append("\n### TTS\n")
            summary.append("| Test | Model | Status | Latency | Audio | VRAM Δ |\n")
            summary.append("|------|-------|--------|---------|-------|--------|\n")
            for r in tts_rows:
                s = r.get("tts", r)
                size = s.get("audio_bytes", 0) or s.get("size", 0)
                summary.append(
                    f"| {r.get('test_name','?')} | {r.get('tts_model','?')} "
                    f"| {s.get('status','?')} | {s.get('latency','?'):.3f}s "
                    f"| {size}B "
                    f"| {'+' if s.get('vram_after',0) and s.get('vram_before',0) else ''}"
                    f"{s.get('vram_after',0)-(s.get('vram_before',0) or 0) if s.get('vram_after') and s.get('vram_before') else '?'} MiB |\n"
                )

        if rt_rows:
            summary.append("\n### TTS→STT Round-trips\n")
            summary.append("| Test | TTS→STT | Exact | WER | CER |\n")
            summary.append("|------|---------|-------|-----|-----|\n")
            for r in rt_rows:
                mark = "✓" if r.get("exact_match") else "✗"
                summary.append(
                    f"| {r.get('test_name','?')} "
                    f"| {r.get('tts_model','?')[:30]}→{r.get('stt_model','?')[:30]} "
                    f"| {mark} | {r.get('wer','?'):.1f}% | {r.get('cer','?'):.1f}% |\n"
                )

    summary.append("\n\n_End of report_\n")
    return "\n".join(summary)


def main():
    parser = argparse.ArgumentParser(
        description="audio.cpp Full Provider Test Matrix",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("command", choices=["list", "run", "resume", "summarize"])
    parser.add_argument("--dir", help="Results directory for resume/summarize")
    parser.add_argument("--dry-run", action="store_true", help="Show test plan without running")
    parser.add_argument("--provider", choices=[p.name for p in PROVIDER_COMBOS],
                        help="Run only this provider combo")
    args = parser.parse_args()

    if args.command == "list":
        print_registry()
        plan = plan_tests()
        print(f"  Total tests in plan: {len(plan)}")
        print(f"    STT-only:  {sum(1 for t in plan if t['type'] == 'stt')}")
        print(f"    TTS-only:  {sum(1 for t in plan if t['type'] == 'tts')}")
        print(f"    Round-trip: {sum(1 for t in plan if t['type'] == 'roundtrip')}")
        return

    if args.command == "summarize":
        if not args.dir:
            print("Error: --dir required for summarize")
            sys.exit(1)
        print(generate_summary(args.dir))
        return

    # run / resume
    api_key = os.environ.get("VK", "")
    if not api_key:
        secret = SERVICES_BASE.parent / ".secret.env"
        if secret.exists():
            with open(secret) as f:
                for line in f:
                    if line.startswith("VK="):
                        api_key = line.strip()[3:].strip('"\'')
                        break
    if not api_key:
        print("Error: VK env var or .secret.env required")
        sys.exit(1)

    if args.command == "run":
        # Create output dir
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
        out = SERVICES_BASE.parent / "data" / ts
        harness = TestHarness(out, api_key)

        plan = plan_tests()
        if args.provider:
            plan = [t for t in plan if t["provider"] == args.provider]

        if args.dry_run:
            print(f"  Test plan: {len(plan)} tests")
            print(f"  Output:    {out}")
            for t in plan:
                t_ = t["type"]
                p_ = t["provider"]
                print(f"    [{t_:<10}] {p_}")
            return

        print(f"  Output: {out}")
        print(f"  Plan:   {len(plan)} tests\n")

        # Group tests by provider for startup/shutdown
        from collections import OrderedDict
        by_provider = OrderedDict()
        for t in plan:
            by_provider.setdefault(t["provider"], []).append(t)

        for prov_name, tests in by_provider.items():
            combo = next(p for p in PROVIDER_COMBOS if p.name == prov_name)
            print(f"\n{'=' * 60}")
            print(f"  Switching to provider: {combo.name}")
            print(f"{'=' * 60}")
            ensure_provider(combo)

            for i, test in enumerate(tests):
                # Reconstruct model objects
                inp_dict = test["input"]
                inp = TestInput(**inp_dict)

                if test["type"] in ("stt",):
                    stt = SttModel(**test["stt"])
                    r = harness.transcribe(stt.bifrost_id, inp.audio_path)
                    if inp.expected_stt:
                        r["wer"] = harness.wer(inp.expected_stt, r.get("transcript", ""))
                        r["cer"] = harness.cer(inp.expected_stt, r.get("transcript", ""))
                        r["exact_match"] = inp.expected_stt.lower() == r.get("transcript", "").lower()
                    r["test_name"] = inp.name
                    r["stt_model"] = stt.bifrost_id
                    harness.save_result(r, f"{prov_name}/stt", inp.name)
                    status = "OK" if r["status"] == 200 else "FAIL"
                    print(f"  [{i+1}/{len(tests)}] {status} STT {stt.family} | {inp.name:<30} | {r.get('latency',0):.3f}s | WER={r.get('wer','?')}%")

                elif test["type"] in ("tts",):
                    tts = TtsModel(**test["tts"])
                    r = harness.synthesize(
                        tts.bifrost_id, inp.text, tts.voice,
                        voice_ref=tts.voice_ref_path if tts.requires_voice_ref else None,
                        ref_text=tts.ref_text if tts.requires_ref_text else None,
                    )
                    r["test_name"] = inp.name
                    r["tts_model"] = tts.bifrost_id
                    harness.save_result(r, f"{prov_name}/tts", inp.name)
                    status = "OK" if r["status"] == 200 else "FAIL"
                    sz = r.get("_audio_size", 0)
                    print(f"  [{i+1}/{len(tests)}] {status} TTS {tts.family} | {inp.name:<30} | {r.get('latency',0):.3f}s | {sz}B")

                elif test["type"] == "roundtrip":
                    tts = TtsModel(**test["tts"])
                    stt = SttModel(**test["stt"])
                    r = harness.roundtrip(tts, stt, inp)
                    status = "OK" if r.get("exact_match") else "MISMATCH" if r.get("wer", 100) < 50 else "FAIL"
                    print(f"  [{i+1}/{len(tests)}] {status} {tts.family}→{stt.family} | {inp.name:<30} | WER={r.get('wer','?')}% CER={r.get('cer','?')}% EM={r.get('exact_match')}")
                    harness.save_result(r, f"{prov_name}/roundtrip", f"{inp.name}_{tts.family}_{stt.family}")

            # Done with this provider
            harness.save_result({"_provider_complete": prov_name, "tests": len(tests)},
                                prov_name, "_metadata")

        # Generate summary
        summary = generate_summary(out)
        summary_path = out / "_summary.md"
        with open(summary_path, "w") as f:
            f.write(summary)
        print(f"\n  Summary: {summary_path}")

        # Write index
        index = {
            "timestamp": ts,
            "providers_tested": list(by_provider.keys()),
            "total_tests": len(plan),
            "output_dir": str(out),
            "summary_file": str(summary_path),
            "metrics": [asdict(m) for m in ALL_METRICS],
        }
        with open(out / "index.json", "w") as f:
            json.dump(index, f, indent=2)
        print(f"  Index:   {out}/index.json")
        print(f"\n  Done. {len(plan)} tests completed.")

    elif args.command == "resume":
        print("Resume not yet implemented. Use 'run' to start fresh.")


if __name__ == "__main__":
    main()
