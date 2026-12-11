# faster-whisper plugin for LiveKit Agents

Speech-to-text for [LiveKit Agents](https://github.com/livekit/agents) using
[faster-whisper](https://github.com/SYSTRAN/faster-whisper), OpenAI's Whisper reimplemented
on CTranslate2, loaded straight into your agent process. No server to run, no audio
leaving the machine, no per-minute bill.

## Installation

```bash
pip install livekit-plugins-faster-whisper            # CPU, or GPU with a system CUDA 12 install
pip install "livekit-plugins-faster-whisper[cuda]"    # GPU, with cuBLAS and cuDNN from pip
```

With the `cuda` extra, the plugin loads the pip-installed CUDA libraries itself, so you
don't need a system CUDA toolkit or `LD_LIBRARY_PATH`.

## Usage

```python
from livekit.agents import AgentServer, AgentSession, JobProcess
from livekit.plugins import faster_whisper, silero

server = AgentServer()


def prewarm(proc: JobProcess) -> None:
    # Load once per process: loading takes seconds and allocates GPU memory.
    stt = faster_whisper.STT(model="large-v3-turbo", language="en")
    stt.warmup()
    proc.userdata["stt"] = stt


server.setup_fnc = prewarm


@server.rtc_session()
async def entrypoint(ctx):
    session = AgentSession(
        vad=silero.VAD.load(),  # required: Whisper is batch, the VAD cuts utterances
        stt=ctx.proc.userdata["stt"],
        # llm=..., tts=...
    )
    ...
```

Whisper isn't a streaming model. `AgentSession` wraps this plugin in a
`stt.StreamAdapter`: the VAD detects the end of speech, and the plugin transcribes
the whole utterance in one pass. So you get final transcripts only, no interim results.

### Options

| Option | Default | What it does |
|---|---|---|
| `model` | `large-v3-turbo` | Model size or name, a Hugging Face repo id, or a local CTranslate2 directory |
| `device` | `auto` | `cuda`, `cpu` or `auto` |
| `compute_type` | `default` | CTranslate2 compute type: `float16` on GPU, `int8` on CPU |
| `language` | `en` | Language code. `None` detects it per utterance, which adds latency |
| `beam_size` | `1` | Beam width. 1 is greedy and fastest |
| `initial_prompt` | none | Text that biases recognition toward names and jargon |
| `download_root` | faster-whisper's cache | Where to cache downloaded models |
| `whisper_model` | none | An already-loaded `WhisperModel` to share |

Change options mid-session with `stt.update_options(language="de")`.

### Picking a model

`large-v3-turbo` on a recent NVIDIA GPU is fast enough for live conversation. On CPU,
start with `small` or `base` and `compute_type="int8"`. Decodes run one at a time per
model instance, so one process serves one conversation's turns in order. For many
concurrent sessions, run more agent processes.

## Development

```bash
uv sync
uv run pytest          # hermetic: a fake model, no download or GPU
uv run ruff check . && uv run ruff format --check . && uv run mypy -p livekit.plugins.faster_whisper
uv run python examples/transcribe.py speech.wav large-v3-turbo cuda
```

## Status

Built while exploring LiveKit Agents for [The Orb](https://github.com/makeratl/livekit-voice-demo),
a voice agent on a fully self-hosted stack. It works and is tested, but it isn't actively
maintained: fork it freely. Unofficial; not affiliated with LiveKit, OpenAI or SYSTRAN.
Tested against livekit-agents 1.9 and faster-whisper 1.2 on Linux with an NVIDIA GPU.

## License

Apache-2.0. Whisper model weights are MIT-licensed by OpenAI.
