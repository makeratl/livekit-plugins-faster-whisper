"""Hermetic tests: a fake model stands in for Whisper, so no download or GPU is needed."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from livekit import rtc
from livekit.agents import APIConnectOptions, stt
from livekit.plugins import faster_whisper
from livekit.plugins.faster_whisper.stt import to_whisper_input


class FakeModel:
    def __init__(self, text: str = " Hello there. ", detected: str = "en") -> None:
        self.text, self.detected, self.calls = text, detected, []

    def transcribe(self, audio: np.ndarray, **kwargs: Any) -> tuple[list[Any], Any]:
        self.calls.append((audio, kwargs))
        return [SimpleNamespace(text=self.text)], SimpleNamespace(language=self.detected)


def tone(rate: int, channels: int, seconds: float = 0.5) -> rtc.AudioFrame:
    n = int(rate * seconds)
    t = np.arange(n) / rate
    mono = (np.sin(2 * np.pi * 440 * t) * 10000).astype(np.int16)
    data = np.repeat(mono, channels)
    return rtc.AudioFrame(data.tobytes(), rate, channels, n)


def test_16k_mono_passes_through_scaled() -> None:
    frame = tone(16000, 1)
    out = to_whisper_input(frame)
    assert out.dtype == np.float32
    assert len(out) == 8000
    np.testing.assert_allclose(out, np.frombuffer(frame.data, np.int16) / 32768.0)


def test_48k_stereo_becomes_16k_mono() -> None:
    out = to_whisper_input(tone(48000, 2))
    assert out.dtype == np.float32
    assert abs(len(out) - 8000) < 200  # the resampler may hold back a few samples
    assert 0.2 < np.abs(out).max() <= 1.0


async def test_recognize_returns_final_transcript_with_options() -> None:
    model = FakeModel()
    s = faster_whisper.STT(whisper_model=model, language="en", initial_prompt="LiveKit")  # type: ignore[arg-type]

    ev = await s.recognize([tone(48000, 1)], conn_options=APIConnectOptions())

    assert ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT
    assert ev.alternatives[0].text == "Hello there."
    _, kwargs = model.calls[0]
    assert kwargs["language"] == "en"
    assert kwargs["initial_prompt"] == "LiveKit"
    assert kwargs["vad_filter"] is False


async def test_language_detection_reports_detected_language() -> None:
    model = FakeModel(detected="fr")
    s = faster_whisper.STT(whisper_model=model, language=None)  # type: ignore[arg-type]
    ev = await s.recognize([tone(16000, 1)], conn_options=APIConnectOptions())
    assert model.calls[0][1]["language"] is None
    assert ev.alternatives[0].language == "fr"


async def test_update_options_applies_to_next_utterance() -> None:
    model = FakeModel()
    s = faster_whisper.STT(whisper_model=model)  # type: ignore[arg-type]
    s.update_options(beam_size=5, language="de")
    await s.recognize([tone(16000, 1)], conn_options=APIConnectOptions())
    assert model.calls[0][1]["beam_size"] == 5
    assert model.calls[0][1]["language"] == "de"


def test_not_streaming() -> None:
    s = faster_whisper.STT(whisper_model=FakeModel())  # type: ignore[arg-type]
    assert s.capabilities.streaming is False
    assert s.provider == "faster-whisper"


class SlowModel(FakeModel):
    """Takes a while per decode and records whether two decodes ever overlapped."""

    def __init__(self) -> None:
        super().__init__()
        self.active = self.max_active = 0
        self.guard = threading.Lock()

    def transcribe(self, audio: np.ndarray, **kwargs: Any) -> tuple[list[Any], Any]:
        with self.guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.05)
        with self.guard:
            self.active -= 1
        return super().transcribe(audio, **kwargs)


def test_one_model_shared_across_event_loops() -> None:
    """Agent servers run jobs as threads, each with its own event loop, and share one
    model between them (prewarm). Concurrent calls must all be transcribed, one decode
    at a time."""
    model = SlowModel()
    s = faster_whisper.STT(whisper_model=model)  # type: ignore[arg-type]
    errors: list[BaseException] = []

    def job() -> None:
        async def turns() -> None:
            for _ in range(3):
                await s.recognize([tone(16000, 1, 0.1)], conn_options=APIConnectOptions())

        try:
            asyncio.run(turns())
        except BaseException as e:  # noqa: BLE001 - surfaced by the assert below
            errors.append(e)

    # daemon threads: a deadlock fails the test instead of hanging it
    threads = [threading.Thread(target=job, daemon=True) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not any(t.is_alive() for t in threads), "a job is stuck waiting on another loop's lock"
    assert not errors, errors
    assert len(model.calls) == 9
    assert model.max_active == 1
