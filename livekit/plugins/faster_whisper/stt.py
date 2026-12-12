# Copyright 2026 Steven Burns
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""faster-whisper as a LiveKit Agents STT, running in-process on a local GPU or CPU.

Whisper is a batch model, so this is a non-streaming STT: it implements
`_recognize_impl` only. `AgentSession` sees `streaming=False` and wraps it in
`stt.StreamAdapter`, driven by a VAD, which hands the plugin one buffer per
utterance.
"""

from __future__ import annotations

import asyncio
import ctypes
import glob
import os
import threading
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from livekit import rtc
from livekit.agents import APIConnectOptions, stt
from livekit.agents.language import LanguageCode
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import AudioBuffer, is_given

from .log import logger

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

WHISPER_SAMPLE_RATE = 16000


@dataclass
class _STTOptions:
    language: str | None
    beam_size: int
    initial_prompt: str | None


class STT(stt.STT):
    """Speech-to-text with faster-whisper, loaded into the agent process."""

    def __init__(
        self,
        *,
        model: str = "large-v3-turbo",
        device: str = "auto",
        compute_type: str = "default",
        language: str | None = "en",
        beam_size: int = 1,
        initial_prompt: str | None = None,
        download_root: str | None = None,
        whisper_model: WhisperModel | None = None,
    ) -> None:
        """Load a faster-whisper model.

        Loading takes seconds and allocates GPU memory, so create this once per
        process, for example in your agent server's prewarm hook, and call `warmup()`.

        Args:
            model: A faster-whisper model size or name ("small", "large-v3-turbo"),
                a Hugging Face repo id, or a local CTranslate2 model directory.
            device: "cuda", "cpu" or "auto".
            compute_type: CTranslate2 compute type, such as "float16" on GPU or
                "int8" on CPU. "default" lets CTranslate2 pick.
            language: Language code to transcribe. `None` detects it per utterance,
                which adds latency.
            beam_size: Beam width. 1 is greedy decoding, the fastest.
            initial_prompt: Text that biases recognition toward names and jargon.
            download_root: Where to cache downloaded models.
            whisper_model: An already-loaded `WhisperModel` to share. When given,
                the model arguments above are ignored.
        """
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        self._opts = _STTOptions(
            language=language, beam_size=beam_size, initial_prompt=initial_prompt
        )
        self._model_name = model
        if whisper_model is None:
            if device in ("cuda", "auto"):
                _preload_cuda_libs()
            from faster_whisper import WhisperModel  # heavy import, keep it lazy

            whisper_model = WhisperModel(
                model, device=device, compute_type=compute_type, download_root=download_root
            )
        self._model = whisper_model
        # One decode at a time per model. A threading lock, taken in the decode thread:
        # agent servers run jobs as threads, each with its own event loop, sharing one
        # model, and an asyncio.Lock belongs to a single loop (a second concurrent call
        # deadlocked, or died with "bound to a different event loop").
        self._lock = threading.Lock()

    @property
    def model(self) -> str:
        """The model name reported in metrics."""
        return self._model_name

    @property
    def provider(self) -> str:
        """The provider name reported in metrics."""
        return "faster-whisper"

    def update_options(
        self,
        *,
        language: NotGivenOr[str | None] = NOT_GIVEN,
        beam_size: NotGivenOr[int] = NOT_GIVEN,
        initial_prompt: NotGivenOr[str | None] = NOT_GIVEN,
    ) -> None:
        """Change decoding options. The change applies from the next utterance."""
        if is_given(language):
            self._opts.language = language
        if is_given(beam_size):
            self._opts.beam_size = beam_size
        if is_given(initial_prompt):
            self._opts.initial_prompt = initial_prompt

    def warmup(self) -> None:
        """Decode one second of silence, so the first real turn doesn't pay for
        CUDA initialization. Blocks; call it at startup."""
        segments, _ = self._model.transcribe(
            np.zeros(WHISPER_SAMPLE_RATE, dtype=np.float32), language=self._opts.language
        )
        list(segments)

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        audio = to_whisper_input(rtc.combine_audio_frames(buffer))
        lang = language if is_given(language) else self._opts.language
        opts = self._opts

        def _decode() -> tuple[str, str]:
            with self._lock:
                return _transcribe()

        def _transcribe() -> tuple[str, str]:
            segments, info = self._model.transcribe(
                audio,
                language=lang,
                beam_size=opts.beam_size,
                initial_prompt=opts.initial_prompt,
                vad_filter=False,  # the session's VAD already cut the utterance
                condition_on_previous_text=False,
            )
            text = " ".join(s.text.strip() for s in segments).strip()
            return text, info.language

        text, detected = await asyncio.to_thread(_decode)

        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id=str(uuid.uuid4()),
            alternatives=[stt.SpeechData(language=LanguageCode(lang or detected), text=text)],
        )


def to_whisper_input(frame: rtc.AudioFrame) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Convert 16-bit PCM at any rate and channel count to mono float32 at 16 kHz."""
    pcm = np.frombuffer(frame.data, dtype=np.int16)
    if frame.num_channels > 1:
        pcm = pcm.reshape(-1, frame.num_channels).mean(axis=1).astype(np.int16)
    if frame.sample_rate != WHISPER_SAMPLE_RATE:
        resampler = rtc.AudioResampler(frame.sample_rate, WHISPER_SAMPLE_RATE, num_channels=1)
        mono = rtc.AudioFrame(pcm.tobytes(), frame.sample_rate, 1, len(pcm))
        out = resampler.push(mono) + resampler.flush()
        pcm = np.frombuffer(b"".join(bytes(f.data) for f in out), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def _preload_cuda_libs() -> None:
    """Load pip-installed cuBLAS and cuDNN so CTranslate2 finds them.

    CTranslate2 opens cuBLAS and cuDNN by soname. When the `cuda` extra is
    installed (nvidia-cublas-cu12, nvidia-cudnn-cu12), loading those copies globally
    first means no system CUDA install or LD_LIBRARY_PATH is needed. Without the
    extra this does nothing.
    """
    try:
        import nvidia.cublas
        import nvidia.cudnn
    except ImportError:
        return
    libdirs = [os.path.join(list(pkg.__path__)[0], "lib") for pkg in (nvidia.cublas, nvidia.cudnn)]
    libs = [so for d in libdirs for so in sorted(glob.glob(os.path.join(d, "*.so*")))]
    # some cuDNN libraries need others loaded first, so retry the ones that failed once
    failed = []
    for so in libs:
        try:
            ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            failed.append(so)
    for so in failed:
        try:
            ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
        except OSError as e:
            logger.debug("failed to preload a CUDA library", extra={"library": so}, exc_info=e)
