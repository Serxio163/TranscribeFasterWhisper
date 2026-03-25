from __future__ import annotations

import os
import time
import ctypes
import glob
from dataclasses import dataclass
from datetime import timedelta
from typing import Callable, Iterable, Literal, Optional

import av
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions

OutputFormat = Literal["txt", "srt"]
ComputeType = Literal["int8", "int8_float16", "float16", "float32"]
TaskType = Literal["transcribe", "translate"]


class TranscriptionCancelled(Exception):
    pass


@dataclass(frozen=True)
class TranscriptionResult:
    source_path: str
    model_size: str
    language: str
    language_probability: float
    duration_seconds: float
    elapsed_seconds: float
    device: str
    compute_type: str
    txt_path: Optional[str]
    srt_path: Optional[str]


def get_default_models_dir() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, "WhisperTranscriber", "models")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _sanitize_duration(seconds: float) -> float:
    if seconds <= 0:
        return 0.0
    if seconds > 7 * 24 * 3600:
        return 0.0
    return float(seconds)


def _av_time_base_seconds() -> Optional[float]:
    tb = getattr(av, "time_base", None)
    if tb is None:
        return None
    if isinstance(tb, (int, float)):
        if tb <= 0:
            return None
        return 1.0 / float(tb)
    try:
        return float(tb)
    except Exception:
        return None



def get_media_duration_seconds(path: str) -> float:
    container = av.open(path)
    try:
        durations: list[float] = []
        for stream in container.streams.audio:
            if stream.duration is not None and stream.time_base is not None:
                durations.append(float(stream.duration * stream.time_base))
            elif stream.frames and stream.rate:
                durations.append(float(stream.frames / stream.rate))
        if durations:
            return _sanitize_duration(max(durations))
        if container.duration is None:
            return 0.0
        tb_seconds = _av_time_base_seconds()
        if tb_seconds is None:
            return 0.0
        return _sanitize_duration(float(container.duration) * tb_seconds)
    finally:
        container.close()


def format_srt_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    ms_total = int(round(seconds * 1000))
    hours = ms_total // 3_600_000
    minutes = (ms_total % 3_600_000) // 60_000
    secs = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_duration_short(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    total = int(seconds)
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def build_output_paths(source_path: str, formats: Iterable[OutputFormat]) -> dict[OutputFormat, str]:
    base_dir = os.path.dirname(source_path)
    stem, _ = os.path.splitext(os.path.basename(source_path))
    out: dict[OutputFormat, str] = {}
    for fmt in formats:
        out[fmt] = os.path.join(base_dir, f"{stem}.{fmt}")
    return out


_DLL_DIR_HANDLES: list[object] = []
_CUDA_DLL_PREPARED = False


def _add_dll_dir(path: str) -> None:
    if not path or not os.path.isdir(path):
        return
    add = getattr(os, "add_dll_directory", None)
    if add is None:
        return
    try:
        handle = add(path)
    except Exception:
        return
    _DLL_DIR_HANDLES.append(handle)


def _prepare_cuda_dll_search_paths() -> None:
    global _CUDA_DLL_PREPARED
    if _CUDA_DLL_PREPARED:
        return
    _CUDA_DLL_PREPARED = True

    for key, value in os.environ.items():
        if not key.startswith("CUDA_PATH"):
            continue
        cuda_root = value.strip()
        if not cuda_root:
            continue
        _add_dll_dir(os.path.join(cuda_root, "bin"))
        _add_dll_dir(os.path.join(cuda_root, "lib", "x64"))

    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    for bin_dir in glob.glob(os.path.join(program_files, "NVIDIA GPU Computing Toolkit", "CUDA", "v*", "bin")):
        _add_dll_dir(bin_dir)

    system_root = os.environ.get("SystemRoot", r"C:\Windows")
    _add_dll_dir(os.path.join(system_root, "System32"))


def _can_load_dll(dll_name: str) -> bool:
    try:
        ctypes.WinDLL(dll_name)
        return True
    except OSError:
        return False


class WhisperModelCache:
    def __init__(
        self,
        default_device: str = "cpu",
        default_compute_type: ComputeType = "int8",
        download_root: Optional[str] = None,
    ) -> None:
        self._default_device = default_device
        self._default_compute_type = default_compute_type
        self._download_root = download_root
        self._models: dict[tuple[str, str, str], WhisperModel] = {}

    def get(
        self,
        model_size: str,
        device: Optional[str] = None,
        compute_type: Optional[ComputeType] = None,
    ) -> WhisperModel:
        resolved_device = device or self._default_device
        resolved_compute = compute_type or self._default_compute_type
        key = (model_size, resolved_device, resolved_compute)
        model = self._models.get(key)
        if model is not None:
            return model
        if self._download_root:
            ensure_dir(self._download_root)
        model = WhisperModel(
            model_size,
            device=resolved_device,
            compute_type=resolved_compute,
            download_root=self._download_root,
        )
        self._models[key] = model
        return model


def transcribe_file(
    *,
    model_cache: WhisperModelCache,
    source_path: str,
    model_size: str,
    language: str,
    device: Optional[str] = None,
    compute_type: Optional[ComputeType] = None,
    output_formats: list[OutputFormat],
    task: TaskType = "transcribe",
    beam_size: int = 5,
    best_of: int = 5,
    vad_filter: bool = True,
    vad_threshold: float = 0.5,
    vad_min_silence_duration_ms: int = 500,
    vad_speech_pad_ms: int = 200,
    compression_ratio_threshold: Optional[float] = 2.4,
    log_prob_threshold: Optional[float] = -1.0,
    no_speech_threshold: Optional[float] = 0.6,
    condition_on_previous_text: bool = True,
    initial_prompt: Optional[str] = None,
    hallucination_silence_threshold: Optional[float] = None,
    on_progress: Optional[Callable[[float, str], None]] = None,
    on_log: Optional[Callable[[str], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> TranscriptionResult:
    if not os.path.exists(source_path):
        raise FileNotFoundError(source_path)

    start_ts = time.perf_counter()
    duration_seconds = get_media_duration_seconds(source_path)

    def log(line: str) -> None:
        if on_log:
            on_log(line)

    def progress(pct: float, status: str) -> None:
        if on_progress:
            on_progress(max(0.0, min(1.0, pct)), status)

    def is_cuda_missing_error(exc: BaseException) -> bool:
        error_text = str(exc).lower()
        return (
            "cublas" in error_text
            or "cublas64" in error_text
            or "cudnn" in error_text
            or "cudnn64" in error_text
            or "cufft" in error_text
            or "cuda" in error_text
        )

    progress(0.0, "Загрузка модели…")
    resolved_device = device or "cpu"
    resolved_compute = compute_type or "int8"
    if resolved_device == "cuda":
        _prepare_cuda_dll_search_paths()
    try:
        model = model_cache.get(model_size, device=resolved_device, compute_type=resolved_compute)
    except Exception as e:
        error_text = str(e).lower()
        if resolved_device == "cuda" and ("cublas" in error_text or "cudnn" in error_text or "cuda" in error_text):
            log("CUDA недоступна, переключаюсь на CPU int8")
            resolved_device = "cpu"
            resolved_compute = "int8"
            model = model_cache.get(model_size, device=resolved_device, compute_type=resolved_compute)
        else:
            raise

    progress(0.0, "Декодирование и распознавание…")
    lang_arg = None if language == "auto" else language

    outputs = build_output_paths(source_path, output_formats)
    txt_path = outputs.get("txt")
    srt_path = outputs.get("srt")

    def run_transcribe(current_model: WhisperModel) -> tuple[list, object]:
        segments_iter, info_obj = current_model.transcribe(
            source_path,
            task=task,
            beam_size=beam_size,
            best_of=best_of,
            language=lang_arg,
            vad_filter=vad_filter,
            vad_parameters=VadOptions(
                threshold=vad_threshold,
                neg_threshold=vad_threshold - 0.15,
                min_speech_duration_ms=250,
                max_speech_duration_s=float("inf"),
                min_silence_duration_ms=vad_min_silence_duration_ms,
                speech_pad_ms=vad_speech_pad_ms,
            )
            if vad_filter
            else None,
            compression_ratio_threshold=compression_ratio_threshold,
            log_prob_threshold=log_prob_threshold,
            no_speech_threshold=no_speech_threshold,
            condition_on_previous_text=condition_on_previous_text,
            initial_prompt=initial_prompt,
            hallucination_silence_threshold=hallucination_silence_threshold,
        )
        collected: list = []
        for segment in segments_iter:
            if is_cancelled and is_cancelled():
                raise TranscriptionCancelled()
            collected.append(segment)
            if duration_seconds > 0:
                progress(
                    segment.end / duration_seconds,
                    f"{format_duration_short(segment.end)} / {format_duration_short(duration_seconds)}",
                )
            else:
                progress(0.0, f"{format_duration_short(segment.end)}")
        return collected, info_obj

    try:
        collected_segments, info = run_transcribe(model)
    except Exception as e:
        if resolved_device == "cuda" and is_cuda_missing_error(e):
            if not _can_load_dll("cublas64_12.dll"):
                log("Не найден cublas64_12.dll. Нужен CUDA 12 runtime (CUDA Toolkit 12.x или CUDA Runtime 12.x).")
            log("CUDA недоступна, переключаюсь на CPU int8")
            resolved_device = "cpu"
            resolved_compute = "int8"
            model = model_cache.get(model_size, device=resolved_device, compute_type=resolved_compute)
            progress(0.0, "Декодирование и распознавание (CPU)…")
            collected_segments, info = run_transcribe(model)
        else:
            raise

    log(f"Detected language: {info.language} ({info.language_probability:.2f})")

    filtered_segments = []
    for segment in collected_segments:
        seg_no_speech = getattr(segment, "no_speech_prob", None)
        if no_speech_threshold is not None and seg_no_speech is not None and seg_no_speech >= no_speech_threshold:
            continue
        seg_logprob = getattr(segment, "avg_logprob", None)
        if log_prob_threshold is not None and seg_logprob is not None and seg_logprob < log_prob_threshold:
            continue
        seg_cr = getattr(segment, "compression_ratio", None)
        if compression_ratio_threshold is not None and seg_cr is not None and seg_cr > compression_ratio_threshold:
            continue
        if (segment.text or "").strip():
            filtered_segments.append(segment)

    if txt_path:
        with open(txt_path, "w", encoding="utf-8") as f:
            for seg in filtered_segments:
                text = (seg.text or "").strip()
                if text:
                    f.write(text)
                    f.write("\n")

    if srt_path:
        with open(srt_path, "w", encoding="utf-8") as f:
            idx = 1
            for seg in filtered_segments:
                text = (seg.text or "").strip()
                if not text:
                    continue
                f.write(str(idx))
                f.write("\n")
                f.write(f"{format_srt_timestamp(seg.start)} --> {format_srt_timestamp(seg.end)}")
                f.write("\n")
                f.write(text)
                f.write("\n\n")
                idx += 1

    elapsed = time.perf_counter() - start_ts
    progress(1.0, f"Готово за {str(timedelta(seconds=int(elapsed)))}")
    log(f"Elapsed: {elapsed:0.1f}s, duration: {duration_seconds:0.1f}s")
    return TranscriptionResult(
        source_path=source_path,
        model_size=model_size,
        language=info.language,
        language_probability=float(info.language_probability),
        duration_seconds=float(duration_seconds),
        elapsed_seconds=float(elapsed),
        device=resolved_device,
        compute_type=resolved_compute,
        txt_path=txt_path,
        srt_path=srt_path,
    )
