#!/usr/bin/env python3
"""Local video-to-logbook pipeline: (optional) auto-editor -> whisper-ctranslate2 -> Ollama -> JSON -> (optional) Git push."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol

logger = logging.getLogger("video_to_logbook")

TagColor = Literal["green", "amber", "blue", "zinc"]
VALID_TAG_COLORS: tuple[TagColor, ...] = ("green", "amber", "blue", "zinc")

OLLAMA_RESPONSE_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "paragraphs": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 3,
        },
        "tags": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "color": {"type": "string", "enum": list(VALID_TAG_COLORS)},
                },
                "required": ["label", "color"],
            },
            "minItems": 1,
            "maxItems": 4,
        },
        "video_title": {"type": "string"},
    },
    "required": ["headline", "paragraphs", "tags", "video_title"],
}


# ---------------------------------------------------------------------------
# Domain Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LogTag:
    label: str
    color: TagColor


@dataclass(frozen=True)
class VideoClip:
    title: str
    duration: str
    url: str


@dataclass(frozen=True)
class SynthesizedContent:
    headline: str
    paragraphs: tuple[str, ...]
    tags: tuple[LogTag, ...]
    video_title: str


@dataclass(frozen=True)
class LogEntry:
    id: str
    sequence: int
    timestamp: str
    tags: tuple[LogTag, ...]
    headline: str
    paragraphs: tuple[str, ...]
    video: VideoClip


# ---------------------------------------------------------------------------
# Interfaces (Dependency Inversion)
# ---------------------------------------------------------------------------


class VideoEditor(Protocol):
    def cut_silence(self, input_video: Path, output_video: Path) -> Path: ...


class Transcriber(Protocol):
    def transcribe(self, video_path: Path, output_dir: Path) -> Path: ...


class DurationProber(Protocol):
    def get_duration(self, video_path: Path) -> str: ...


class LogSynthesizer(Protocol):
    def synthesize(self, transcript: str, prompt_template: str) -> SynthesizedContent: ...


class LogRepository(Protocol):
    def next_sequence(self) -> int: ...
    def save(self, entry: LogEntry) -> Path: ...


class GitPublisher(Protocol):
    def publish(self, file_path: Path, commit_message: str) -> None: ...


# ---------------------------------------------------------------------------
# Infrastructure Adapters
# ---------------------------------------------------------------------------


class AutoEditorAdapter:
    def __init__(self, binary: str = "auto-editor") -> None:
        self._binary = binary

    def cut_silence(self, input_video: Path, output_video: Path) -> Path:
        executable = _resolve_binary(self._binary, "auto-editor")
        cmd = [
            executable,
            _to_executable_path(input_video, executable),
            "--output",
            _to_executable_path(output_video, executable),
            "--no-open",
        ]
        _run_command(cmd, step_name="auto-editor")

        if not output_video.exists():
            raise FileNotFoundError(f"auto-editor did not produce expected file: {output_video}")
        return output_video


class WhisperCTranslate2Adapter:
    def __init__(
        self,
        binary: str = "whisper-ctranslate2",
        model: str = "large-v3-turbo",
        device: str = "auto",
        compute_type: str = "default",
        language: str | None = None,
        beam_size: int = 1,
        vad_filter: bool = True,
        threads: int | None = None,
        condition_on_previous_text: bool = False,
    ) -> None:
        self._binary = binary
        self._model = model
        self._device = device
        self._compute_type = compute_type
        self._language = language
        self._beam_size = beam_size
        self._vad_filter = vad_filter
        self._threads = threads
        self._condition_on_previous_text = condition_on_previous_text

    def transcribe(self, video_path: Path, output_dir: Path) -> Path:
        executable = _resolve_binary(self._binary, "whisper-ctranslate2")
        cmd = [
            executable,
            str(video_path),
            "--model",
            self._model,
            "--device",
            self._device,
            "--compute_type",
            self._compute_type,
            "--beam_size",
            str(self._beam_size),
            "--vad_filter",
            "True" if self._vad_filter else "False",
            "--condition_on_previous_text",
            "True" if self._condition_on_previous_text else "False",
            "--output_format",
            "txt",
            "--output_dir",
            str(output_dir),
        ]
        if self._language:
            cmd.extend(["--language", self._language])
        if self._threads is not None and self._threads > 0:
            cmd.extend(["--threads", str(self._threads)])

        _run_command(cmd, step_name="whisper-ctranslate2")

        transcript_path = output_dir / f"{video_path.stem}.txt"
        if not transcript_path.exists():
            raise FileNotFoundError(f"Expected transcript not found: {transcript_path}")
        return transcript_path


class FfprobeDurationAdapter:
    def __init__(self, binary: str = "ffprobe") -> None:
        self._binary = binary

    def get_duration(self, video_path: Path) -> str:
        executable = _resolve_binary(self._binary, "ffprobe")
        cmd = [
            executable,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ]
        result = _run_command(cmd, step_name="ffprobe", capture_output=True)
        total_seconds = round(float(result.stdout.strip()))
        minutes, seconds = divmod(total_seconds, 60)
        return f"{minutes:02d}:{seconds:02d}"


class OllamaHttpSynthesizer:
    def __init__(
        self,
        model: str = "gemma4:12b-it-qat",
        host: str = "http://localhost:11434",
        timeout_seconds: int = 120,
        num_ctx: int = 8192,
        temperature: float = 0.2,
        num_predict: int = 512,
        default_tag: LogTag = LogTag(label="#log", color="blue"),
    ) -> None:
        self._model = model
        normalized = host.strip().rstrip("/")
        if not normalized.startswith(("http://", "https://")):
            normalized = f"http://{normalized}"
        self._endpoint = (
            normalized if normalized.endswith("/api/generate") else f"{normalized}/api/generate"
        )
        self._timeout = timeout_seconds
        self._num_ctx = num_ctx
        self._temperature = temperature
        self._num_predict = num_predict
        self._default_tag = default_tag

    def synthesize(self, transcript: str, prompt_template: str) -> SynthesizedContent:
        if "{transcript}" in prompt_template:
            prompt = prompt_template.replace("{transcript}", transcript.strip())
        else:
            prompt = f"{prompt_template.strip()}\n\n{transcript.strip()}"

        payload = json.dumps(
            {
                "model": self._model,
                "prompt": prompt,
                "format": OLLAMA_RESPONSE_SCHEMA,
                "stream": False,
                "options": {
                    "num_ctx": self._num_ctx,
                    "temperature": self._temperature,
                    "num_predict": self._num_predict,
                },
            }
        ).encode("utf-8")

        request = urllib.request.Request(
            self._endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"Ollama returned HTTP {exc.code} from {self._endpoint}: {error_body}"
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(
                f"Failed to reach Ollama at {self._endpoint} ({exc}). Is Ollama running?"
            ) from exc

        raw_json = body.get("response", "")
        return _parse_synthesized_json(raw_json, default_tag=self._default_tag)


class FileSystemLogRepository:
    def __init__(self, logs_dir: Path) -> None:
        self._logs_dir = logs_dir

    def next_sequence(self) -> int:
        if not self._logs_dir.exists():
            return 1

        max_seq = 0
        for file_path in self._logs_dir.glob("*.json"):
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
                seq = int(data.get("sequence", 0))
                max_seq = max(max_seq, seq)
            except (json.JSONDecodeError, ValueError, TypeError):
                logger.warning("Skipping unreadable log file: %s", file_path)
                continue
        return max_seq + 1

    def save(self, entry: LogEntry) -> Path:
        self._logs_dir.mkdir(parents=True, exist_ok=True)
        slug = _slugify(entry.headline)
        filename = f"{entry.sequence:04d}-{slug}.json"
        output_path = self._logs_dir / filename

        output_path.write_text(
            json.dumps(asdict(entry), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return output_path


class SubprocessGitPublisher:
    def __init__(self, repo_dir: Path, binary: str = "git") -> None:
        self._repo_dir = repo_dir.resolve()
        self._binary = binary

    def publish(self, file_path: Path, commit_message: str) -> None:
        executable = _resolve_binary(self._binary, "git")
        check = subprocess.run(
            [executable, "-C", str(self._repo_dir), "rev-parse", "--is-inside-work-tree"],
            check=False,
            text=True,
            capture_output=True,
        )
        if check.returncode != 0:
            raise FileNotFoundError(f"Not a git repository: {self._repo_dir}")

        resolved_file = file_path.resolve()
        try:
            relative_path = resolved_file.relative_to(self._repo_dir)
        except ValueError as exc:
            raise ValueError(
                f"Cannot git-add {resolved_file}: it is outside repo {self._repo_dir}"
            ) from exc

        _run_command(
            [executable, "-C", str(self._repo_dir), "add", str(relative_path)],
            step_name="git add",
        )
        _run_command(
            [executable, "-C", str(self._repo_dir), "commit", "-m", commit_message],
            step_name="git commit",
        )
        _run_command([executable, "-C", str(self._repo_dir), "push"], step_name="git push")


# ---------------------------------------------------------------------------
# Application Use Case
# ---------------------------------------------------------------------------


class VideoToLogPipeline:
    def __init__(
        self,
        editor: VideoEditor,
        transcriber: Transcriber,
        prober: DurationProber,
        synthesizer: LogSynthesizer,
        repository: LogRepository,
        publisher: GitPublisher | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._editor = editor
        self._transcriber = transcriber
        self._prober = prober
        self._synthesizer = synthesizer
        self._repository = repository
        self._publisher = publisher
        self._clock = clock

    def execute(
        self,
        input_video: Path,
        prompt_path: Path,
        work_dir: Path,
        video_url: str = "",
        cut_silence: bool = False,
        edited_dir: Path | None = None,
        push: bool = False,
    ) -> Path:
        if not input_video.exists():
            raise FileNotFoundError(f"Input video not found: {input_video}")
        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

        pipeline_start = time.perf_counter()
        total_steps = 3 + int(cut_silence) + int(push)
        step = 0
        work_dir.mkdir(parents=True, exist_ok=True)

        working_video = input_video
        if cut_silence:
            step += 1
            target_dir = edited_dir.expanduser() if edited_dir is not None else input_video.parent
            target_dir.mkdir(parents=True, exist_ok=True)
            edited_video = target_dir / f"{input_video.stem}_edited{input_video.suffix}"
            with _timed_step(step, total_steps, f"Running auto-editor on {input_video.name}..."):
                self._editor.cut_silence(input_video, edited_video)
            logger.info("Saved edited video: %s", edited_video)
            working_video = edited_video

        step += 1
        with _timed_step(step, total_steps, f"Transcribing {working_video.name} with whisper-ctranslate2..."):
            transcript_path = self._transcriber.transcribe(working_video, work_dir)
            transcript_text = transcript_path.read_text(encoding="utf-8").strip()
            if not transcript_text:
                raise ValueError(f"Transcript file is empty: {transcript_path}")

        step += 1
        with _timed_step(step, total_steps, "Generating structured logbook entry with Ollama..."):
            prompt_template = prompt_path.read_text(encoding="utf-8")
            content = self._synthesizer.synthesize(transcript_text, prompt_template)

        step += 1
        with _timed_step(step, total_steps, "Building and saving JSON log entry..."):
            sequence = self._repository.next_sequence()
            duration = self._prober.get_duration(working_video)
            timestamp = self._clock().astimezone(timezone.utc).isoformat(timespec="seconds")

            entry = LogEntry(
                id=f"#{sequence:03d}",
                sequence=sequence,
                timestamp=timestamp,
                tags=content.tags,
                headline=content.headline,
                paragraphs=content.paragraphs,
                video=VideoClip(
                    title=content.video_title,
                    duration=duration,
                    url=video_url,
                ),
            )
            output_path = self._repository.save(entry)

        if push:
            if self._publisher is None:
                raise RuntimeError("GitPublisher is required when push=True.")
            step += 1
            with _timed_step(step, total_steps, f"Committing and pushing {output_path.name} to Git..."):
                self._publisher.publish(
                    output_path,
                    commit_message=f"log: add {entry.id} - {entry.headline}",
                )

        logger.info("Total pipeline time: %.2fs", time.perf_counter() - pipeline_start)
        return output_path


# ---------------------------------------------------------------------------
# Pure Helpers
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _timed_step(step: int, total_steps: int, message: str) -> Iterator[None]:
    logger.info("[%d/%d] %s", step, total_steps, message)
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    logger.info("[%d/%d] Completed in %.2fs", step, total_steps, elapsed)


def _resolve_binary(binary: str, tool_name: str) -> str:
    has_path_sep = "/" in binary or "\\" in binary or binary.startswith("~")
    expanded = str(Path(binary).expanduser()) if has_path_sep else binary
    resolved = shutil.which(expanded)
    if resolved is None:
        raise FileNotFoundError(
            f"{tool_name} executable not found: '{expanded}'. "
            "Ensure it is installed and on your PATH, or specify its path explicitly."
        )
    return resolved


def _run_command(
    cmd: list[str],
    step_name: str,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    logger.debug("Running command: %s", " ".join(cmd))
    result = subprocess.run(
        cmd,
        check=False,
        text=True,
        capture_output=capture_output,
    )
    if result.returncode != 0:
        details = f"\n{result.stderr.strip()}" if capture_output and result.stderr else ""
        raise RuntimeError(f"{step_name} failed with exit code {result.returncode}.{details}")
    return result


def _parse_tag_color(raw_color: str) -> TagColor:
    normalized = raw_color.strip().lower()
    for valid in VALID_TAG_COLORS:
        if normalized == valid:
            return valid
    return "zinc"


def _parse_synthesized_json(
    raw_json: str,
    default_tag: LogTag = LogTag(label="#log", color="blue"),
) -> SynthesizedContent:
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Ollama returned invalid JSON:\n{raw_json}") from exc

    headline = str(data.get("headline", "")).strip()
    paragraphs = tuple(str(p).strip() for p in data.get("paragraphs", []) if str(p).strip())
    video_title = str(data.get("video_title", "")).strip() or headline

    if not headline or not paragraphs:
        raise ValueError(f"Missing required fields in Ollama response: {data}")

    tags: list[LogTag] = []
    for raw_tag in data.get("tags", []):
        if not isinstance(raw_tag, dict):
            continue
        label = str(raw_tag.get("label", "")).strip().lower()
        if not label:
            continue
        if not label.startswith("#"):
            label = f"#{label}"
        color = _parse_tag_color(str(raw_tag.get("color", "zinc")))
        tags.append(LogTag(label=label, color=color))

    if not tags:
        tags.append(default_tag)

    return SynthesizedContent(
        headline=headline,
        paragraphs=paragraphs,
        tags=tuple(tags),
        video_title=video_title,
    )


def _slugify(text: str, max_length: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_length].rstrip("-") or "log-entry"


def _load_dotenv(env_path: Path = Path(".env")) -> None:
    """Load key=value pairs from a .env file without overriding existing shell env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, os.path.expandvars(value))


def _to_executable_path(path: Path, executable: str) -> str:
    """Convert POSIX paths to Windows paths when invoking a .exe binary from WSL."""
    if not executable.lower().endswith(".exe") or shutil.which("wslpath") is None:
        return str(path)

    resolved = path.resolve()
    if resolved.exists():
        result = _run_command(["wslpath", "-w", str(resolved)], step_name="wslpath", capture_output=True)
        return result.stdout.strip()

    # wslpath fails on non-existent files, so translate the parent directory first.
    parent = resolved.parent
    parent.mkdir(parents=True, exist_ok=True)
    result = _run_command(["wslpath", "-w", str(parent)], step_name="wslpath", capture_output=True)
    win_parent = result.stdout.strip().rstrip("\\")
    return f"{win_parent}\\{resolved.name}"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcribe, generate a structured JSON log entry, and optionally cut silence or push to Git."
    )
    parser.add_argument("video", type=Path, help="Path to the input video file")
    parser.add_argument(
        "--prompt",
        type=Path,
        default=Path(os.environ.get("LOGBOOK_PROMPT", "prompt.txt")),
        help="Path to the Ollama prompt template file (env: LOGBOOK_PROMPT, default: prompt.txt)",
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path(os.environ.get("LOGBOOK_REPO_DIR", ".")),
        help="Path to the target Git repo (env: LOGBOOK_REPO_DIR, default: current directory)",
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=Path(env_logs) if (env_logs := os.environ.get("LOGBOOK_LOGS_DIR")) else None,
        help="Directory for JSON log files (env: LOGBOOK_LOGS_DIR, default: <repo-dir>/content/logs)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Directory for intermediate transcript output (default: auto-cleaned temp dir)",
    )
    parser.add_argument(
        "--video-url",
        type=str,
        default=os.environ.get("YOUTUBE_URL_DEFAULT", ""),
        help="Optional URL to attach to the log entry (env: YOUTUBE_URL_DEFAULT)",
    )

    # Silence editing options
    parser.add_argument(
        "--cut-silence",
        action="store_true",
        help="Run auto-editor to remove silences before transcribing (default: off)",
    )
    parser.add_argument(
        "--edited-dir",
        type=Path,
        default=Path(env_edited) if (env_edited := os.environ.get("LOGBOOK_EDITED_DIR")) else None,
        help="Directory to save edited videos when --cut-silence is used (env: LOGBOOK_EDITED_DIR, default: input video folder)",
    )

    # Ollama options
    parser.add_argument(
        "--ollama-host",
        type=str,
        default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        help="Ollama base URL (env: OLLAMA_HOST, default: http://localhost:11434)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("OLLAMA_MODEL", "gemma3:1b"),
        help="Ollama model name (env: OLLAMA_MODEL, default: gemma3:1b)",
    )
    parser.add_argument(
        "--ollama-timeout",
        type=int,
        default=120,
        help="Ollama HTTP request timeout in seconds (default: 120)",
    )
    parser.add_argument(
        "--ollama-num-ctx",
        type=int,
        default=int(os.environ.get("OLLAMA_NUM_CTX", "8192")),
        help="Ollama context window size in tokens (env: OLLAMA_NUM_CTX, default: 8192)",
    )
    parser.add_argument(
        "--ollama-temperature",
        type=float,
        default=float(os.environ.get("OLLAMA_TEMPERATURE", "0.2")),
        help="Ollama sampling temperature (env: OLLAMA_TEMPERATURE, default: 0.2)",
    )
    parser.add_argument(
        "--ollama-num-predict",
        type=int,
        default=int(os.environ.get("OLLAMA_NUM_PREDICT", "512")),
        help="Ollama max tokens to generate (env: OLLAMA_NUM_PREDICT, default: 512)",
    )

    # Whisper options
    parser.add_argument(
        "--whisper-model",
        type=str,
        default=os.environ.get("WHISPER_MODEL", "large-v3-turbo"),
        help="Whisper model size (env: WHISPER_MODEL, default: large-v3-turbo)",
    )
    parser.add_argument(
        "--whisper-device",
        type=str,
        default=os.environ.get("WHISPER_DEVICE", "auto"),
        help="Whisper device: auto, cpu, or cuda (env: WHISPER_DEVICE, default: auto)",
    )
    parser.add_argument(
        "--whisper-compute-type",
        type=str,
        default=os.environ.get("WHISPER_COMPUTE_TYPE", "default"),
        help="Whisper compute type, e.g. int8, float16, default (env: WHISPER_COMPUTE_TYPE)",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=os.environ.get("WHISPER_LANGUAGE"),
        help="Spoken language code, e.g. en (env: WHISPER_LANGUAGE, default: auto-detect)",
    )

    # Binary overrides
    parser.add_argument(
        "--auto-editor-bin",
        type=str,
        default=os.environ.get("AUTO_EDITOR_BIN", "auto-editor"),
        help="Path or command name for auto-editor (env: AUTO_EDITOR_BIN, default: auto-editor)",
    )

    # Output & Git behavior
    parser.add_argument(
        "--push",
        action="store_true",
        help="Run git add, commit, and push in --repo-dir after generating the JSON file",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--whisper-beam-size",
        type=int,
        default=int(os.environ.get("WHISPER_BEAM_SIZE", "1")),
        help="Whisper beam size; 1 = fastest greedy decoding, 5 = default beam search (env: WHISPER_BEAM_SIZE)",
    )
    parser.add_argument(
        "--no-vad-filter",
        action="store_true",
        help="Disable Silero VAD silence filtering before transcription",
    )
    parser.add_argument(
        "--whisper-threads",
        type=int,
        default=int(t) if (t := os.environ.get("WHISPER_THREADS")) else None,
        help="CPU threads for CTranslate2; match physical cores (env: WHISPER_THREADS)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    logs_dir = args.logs_dir if args.logs_dir is not None else args.repo_dir / "content" / "logs"

    pipeline = VideoToLogPipeline(
        editor=AutoEditorAdapter(binary=args.auto_editor_bin),
        transcriber=WhisperCTranslate2Adapter(
            model=args.whisper_model,
            device=args.whisper_device,
            compute_type=args.whisper_compute_type,
            language=args.language,
            beam_size=args.whisper_beam_size,
            vad_filter=not args.no_vad_filter,
            threads=args.whisper_threads,
        ),
        prober=FfprobeDurationAdapter(),
        synthesizer=OllamaHttpSynthesizer(
            model=args.model,
            host=args.ollama_host,
            timeout_seconds=args.ollama_timeout,
            num_ctx=args.ollama_num_ctx,
            temperature=args.ollama_temperature,
            num_predict=args.ollama_num_predict,
        ),
        repository=FileSystemLogRepository(logs_dir=logs_dir),
        publisher=SubprocessGitPublisher(repo_dir=args.repo_dir),
    )

    try:
        with contextlib.ExitStack() as stack:
            if args.work_dir is not None:
                work_dir = args.work_dir
            else:
                work_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="video-logbook-")))

            output_file = pipeline.execute(
                input_video=args.video,
                prompt_path=args.prompt,
                work_dir=work_dir,
                video_url=args.video_url,
                cut_silence=args.cut_silence,
                edited_dir=args.edited_dir,
                push=args.push,
            )
    except Exception as exc:
        logger.error("%s", exc)
        return 1

    logger.info("Done! Created log entry: %s", output_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())