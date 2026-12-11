"""Transcribe a WAV file with the plugin and report decode time.

Usage: python examples/transcribe.py speech.wav [model] [device]
"""

from __future__ import annotations

import asyncio
import sys
import time
import wave

from livekit import rtc
from livekit.agents import APIConnectOptions
from livekit.plugins import faster_whisper


async def main() -> None:
    path = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 else "large-v3-turbo"
    device = sys.argv[3] if len(sys.argv) > 3 else "auto"

    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2, "expects 16-bit PCM"
        frame = rtc.AudioFrame(
            w.readframes(w.getnframes()), w.getframerate(), w.getnchannels(), w.getnframes()
        )

    start = time.perf_counter()
    stt = faster_whisper.STT(model=model, device=device)
    stt.warmup()
    print(f"loaded {model} in {time.perf_counter() - start:.1f} s")

    start = time.perf_counter()
    ev = await stt.recognize([frame], conn_options=APIConnectOptions())
    print(f"{(time.perf_counter() - start) * 1000:.0f} ms: {ev.alternatives[0].text!r}")


if __name__ == "__main__":
    asyncio.run(main())
