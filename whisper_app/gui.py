from __future__ import annotations

import os
import queue
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from tkinter import filedialog, messagebox, ttk
from typing import Literal, Optional

from .transcriber import TranscriptionCancelled, WhisperModelCache, transcribe_file


@dataclass(frozen=True)
class UiProgress:
    fraction: float
    status: str


@dataclass(frozen=True)
class UiDone:
    txt_path: Optional[str]
    srt_path: Optional[str]
    language: str
    language_probability: float
    elapsed_seconds: float
    device: str
    compute_type: str


@dataclass(frozen=True)
class UiError:
    message: str


@dataclass(frozen=True)
class UiLog:
    line: str


UiEvent = UiProgress | UiDone | UiError | UiLog


class WhisperTranscriberApp:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("Whisper Transcriber")
        self.root.geometry("640x340")
        self.root.minsize(640, 340)
        self.root.resizable(True, False)

        self._events: queue.Queue[UiEvent] = queue.Queue()
        self._worker_thread: Optional[threading.Thread] = None
        self._cancel_flag = threading.Event()
        self._run_started_ts: Optional[float] = None

        self._model_cache = WhisperModelCache(download_root=self._default_models_dir())

        self._file_var = tk.StringVar(value="")
        self._model_var = tk.StringVar(value="small")
        self._lang_var = tk.StringVar(value="auto")
        self._device_var = tk.StringVar(value="cpu")
        self._compute_var = tk.StringVar(value="int8")
        self._vad_var = tk.BooleanVar(value=True)
        self._reset_context_var = tk.BooleanVar(value=False)
        self._prompt_var = tk.StringVar(value="")
        self._progress_var = tk.DoubleVar(value=0.0)
        self._progress_text_var = tk.StringVar(value="Прогресс: 0% | 00:00")
        self._result_var = tk.StringVar(value="Результат: —")

        self._build_ui()
        self.root.after(100, self._drain_events)

    def run(self) -> None:
        self.root.mainloop()

    def _default_models_dir(self) -> str:
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "WhisperTranscriber", "models")

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        top = ttk.Frame(outer)
        top.pack(fill="x")

        pick_btn = ttk.Button(top, text="Выбрать файл", command=self._pick_file)
        pick_btn.grid(row=0, column=0, padx=(0, 8))

        model_label = ttk.Label(top, text="Модель:")
        model_label.grid(row=0, column=1, sticky="w")
        model_box = ttk.Combobox(
            top,
            textvariable=self._model_var,
            values=["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"],
            state="normal",
            width=16,
        )
        model_box.grid(row=0, column=2, padx=(4, 8))

        lang_label = ttk.Label(top, text="Язык:")
        lang_label.grid(row=0, column=3, sticky="w")
        lang_box = ttk.Combobox(
            top,
            textvariable=self._lang_var,
            values=["auto", "ru", "en", "de", "fr", "es", "it", "uk", "zh", "ja", "ko"],
            state="readonly",
            width=8,
        )
        lang_box.grid(row=0, column=4, padx=(4, 8))

        start_btn = ttk.Button(top, text="Старт", command=self._start)
        start_btn.grid(row=0, column=5, padx=(0, 8))

        clear_btn = ttk.Button(top, text="Очистить", command=self._clear)
        clear_btn.grid(row=0, column=6)

        device_label = ttk.Label(top, text="Устройство:")
        device_label.grid(row=1, column=1, sticky="w", pady=(6, 0))
        device_box = ttk.Combobox(
            top,
            textvariable=self._device_var,
            values=["cpu", "cuda"],
            state="readonly",
            width=8,
        )
        device_box.grid(row=1, column=2, padx=(4, 8), pady=(6, 0), sticky="w")
        device_box.bind("<<ComboboxSelected>>", self._on_device_changed)

        compute_label = ttk.Label(top, text="Тип:")
        compute_label.grid(row=1, column=3, sticky="w", pady=(6, 0))
        compute_box = ttk.Combobox(
            top,
            textvariable=self._compute_var,
            values=["int8", "float16", "int8_float16", "float32"],
            state="readonly",
            width=12,
        )
        compute_box.grid(row=1, column=4, padx=(4, 8), pady=(6, 0), sticky="w")

        vad_check = ttk.Checkbutton(top, text="VAD", variable=self._vad_var)
        vad_check.grid(row=1, column=5, padx=(0, 8), pady=(6, 0), sticky="w")

        reset_check = ttk.Checkbutton(top, text="Сброс контекста", variable=self._reset_context_var)
        reset_check.grid(row=1, column=6, pady=(6, 0), sticky="w")

        prompt_label = ttk.Label(top, text="Промпт:")
        prompt_label.grid(row=2, column=1, sticky="w", pady=(6, 0))
        prompt_entry = ttk.Entry(top, textvariable=self._prompt_var, width=58)
        prompt_entry.grid(row=2, column=2, columnspan=5, sticky="we", pady=(6, 0), padx=(4, 8))

        self._controls = {
            "pick_btn": pick_btn,
            "model_box": model_box,
            "lang_box": lang_box,
            "device_box": device_box,
            "compute_box": compute_box,
            "vad_check": vad_check,
            "reset_check": reset_check,
            "prompt_entry": prompt_entry,
            "start_btn": start_btn,
            "clear_btn": clear_btn,
        }

        file_frame = ttk.Frame(outer, padding=(0, 10, 0, 10))
        file_frame.pack(fill="x")
        file_label = ttk.Label(file_frame, textvariable=self._file_var, wraplength=610)
        file_label.pack(anchor="w")

        progress_frame = ttk.Frame(outer)
        progress_frame.pack(fill="x")

        progress_bar = ttk.Progressbar(
            progress_frame,
            variable=self._progress_var,
            maximum=100.0,
            mode="determinate",
        )
        progress_bar.pack(fill="x")

        progress_text = ttk.Label(progress_frame, textvariable=self._progress_text_var)
        progress_text.pack(anchor="w", pady=(6, 0))

        result_label = ttk.Label(outer, textvariable=self._result_var, wraplength=610)
        result_label.pack(anchor="w", pady=(10, 6))

        log_frame = ttk.Frame(outer)
        log_frame.pack(fill="both", expand=True)
        self._log_text = tk.Text(log_frame, height=8, wrap="word")
        self._log_text.pack(side="left", fill="both", expand=True)
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self._log_text.yview)
        log_scroll.pack(side="right", fill="y")
        self._log_text.configure(yscrollcommand=log_scroll.set)

    def _set_controls_enabled(self, enabled: bool) -> None:
        state: Literal["normal", "disabled"] = "normal" if enabled else "disabled"
        self._controls["pick_btn"].configure(state=state)
        self._controls["model_box"].configure(state="normal" if enabled else "disabled")
        self._controls["lang_box"].configure(state="readonly" if enabled else "disabled")
        self._controls["device_box"].configure(state="readonly" if enabled else "disabled")
        self._controls["compute_box"].configure(state="readonly" if enabled else "disabled")
        self._controls["vad_check"].configure(state=state)
        self._controls["reset_check"].configure(state=state)
        self._controls["prompt_entry"].configure(state=state)
        self._controls["start_btn"].configure(state=state)

    def _pick_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Выберите аудио/видео файл",
            filetypes=[
                ("Audio/Video", "*.mp3 *.wav *.flac *.m4a *.mp4 *.ogg *.aac *.avi *.webm *.mkv *.mov"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self._file_var.set(path)
            self._result_var.set("Результат: —")

    def _clear(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            messagebox.showinfo("Занято", "Идёт транскрибация. Дождитесь завершения.")
            return
        self._file_var.set("")
        self._progress_var.set(0.0)
        self._progress_text_var.set("Прогресс: 0% | 00:00")
        self._result_var.set("Результат: —")
        self._log_text.delete("1.0", "end")
        self._run_started_ts = None

    def _on_device_changed(self, _event: object) -> None:
        device = self._device_var.get()
        if device == "cuda":
            if self._compute_var.get() == "int8":
                self._compute_var.set("float16")
        else:
            if self._compute_var.get() == "float16":
                self._compute_var.set("int8")

    def _start(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            messagebox.showinfo("Занято", "Транскрибация уже запущена.")
            return

        source_path = self._file_var.get().strip()
        if not source_path:
            messagebox.showwarning("Файл не выбран", "Сначала выберите файл.")
            return
        if not os.path.exists(source_path):
            messagebox.showerror("Файл не найден", source_path)
            return

        self._cancel_flag.clear()
        self._run_started_ts = time.perf_counter()
        self._log_text.delete("1.0", "end")
        self._append_log(f"Файл: {source_path}")
        self._append_log(
            f"Модель: {self._model_var.get()}, язык: {self._lang_var.get()}, "
            f"устройство: {self._device_var.get()}, тип: {self._compute_var.get()}"
        )
        self._append_log(
            f"VAD: {'on' if self._vad_var.get() else 'off'}, "
            f"сброс контекста: {'on' if self._reset_context_var.get() else 'off'}"
        )
        if self._prompt_var.get().strip():
            self._append_log("Промпт: задан")

        self._set_controls_enabled(False)
        self._progress_var.set(0.0)
        self._progress_text_var.set("Прогресс: 0% | 00:00")
        self._result_var.set("Результат: —")

        self._worker_thread = threading.Thread(
            target=self._worker,
            args=(
                source_path,
                self._model_var.get(),
                self._lang_var.get(),
                self._device_var.get(),
                self._compute_var.get(),
                self._vad_var.get(),
                self._reset_context_var.get(),
                self._prompt_var.get(),
            ),
            daemon=True,
        )
        self._worker_thread.start()

    def _worker(
        self,
        source_path: str,
        model_size: str,
        language: str,
        device: str,
        compute_type: str,
        vad_filter: bool,
        reset_context: bool,
        prompt: str,
    ) -> None:
        def on_progress(fraction: float, status: str) -> None:
            self._events.put(UiProgress(fraction=fraction, status=status))

        def on_log(line: str) -> None:
            self._events.put(UiLog(line=line))

        def is_cancelled() -> bool:
            return self._cancel_flag.is_set()

        try:
            initial_prompt = prompt.strip() or None
            result = transcribe_file(
                model_cache=self._model_cache,
                source_path=source_path,
                model_size=model_size,
                language=language,
                device=device,
                compute_type=compute_type,
                output_formats=["txt", "srt"],
                vad_filter=vad_filter,
                condition_on_previous_text=not reset_context,
                initial_prompt=initial_prompt,
                on_progress=on_progress,
                on_log=on_log,
                is_cancelled=is_cancelled,
            )
            self._events.put(
                UiDone(
                    txt_path=result.txt_path,
                    srt_path=result.srt_path,
                    language=result.language,
                    language_probability=result.language_probability,
                    elapsed_seconds=result.elapsed_seconds,
                    device=result.device,
                    compute_type=result.compute_type,
                )
            )
        except TranscriptionCancelled:
            self._events.put(UiError(message="Отменено"))
        except Exception as e:
            self._events.put(UiError(message=str(e)))

    def _drain_events(self) -> None:
        try:
            while True:
                ev = self._events.get_nowait()
                if isinstance(ev, UiProgress):
                    self._apply_progress(ev)
                elif isinstance(ev, UiLog):
                    self._append_log(ev.line)
                elif isinstance(ev, UiDone):
                    self._apply_done(ev)
                elif isinstance(ev, UiError):
                    self._apply_error(ev)
        except queue.Empty:
            pass
        self.root.after(100, self._drain_events)

    def _apply_progress(self, ev: UiProgress) -> None:
        self._progress_var.set(ev.fraction * 100.0)
        elapsed = 0.0
        if self._run_started_ts is not None:
            elapsed = time.perf_counter() - self._run_started_ts
        mm = int(elapsed) // 60
        ss = int(elapsed) % 60
        pct = int(round(ev.fraction * 100))
        eta = self._estimate_eta_seconds(ev.fraction, elapsed)
        eta_text = "—" if eta is None else self._format_duration_short(eta)
        self._progress_text_var.set(
            f"Прогресс: {pct}% | {mm:02d}:{ss:02d} | ETA: {eta_text} | {ev.status}"
        )

    def _estimate_eta_seconds(self, fraction: float, elapsed: float) -> Optional[float]:
        if fraction <= 0 or elapsed <= 1.0:
            return None
        remaining = elapsed * (1.0 - fraction) / fraction
        if remaining > 7 * 24 * 3600:
            return None
        return float(max(0.0, remaining))

    def _format_duration_short(self, seconds: float) -> str:
        total = int(seconds)
        hours = total // 3600
        minutes = (total % 3600) // 60
        secs = total % 60
        if hours > 0:
            return f"{hours}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def _apply_done(self, ev: UiDone) -> None:
        self._set_controls_enabled(True)
        self._progress_var.set(100.0)
        self._append_log(f"Detected: {ev.language} ({ev.language_probability:.2f})")
        self._append_log(f"Устройство: {ev.device}, тип: {ev.compute_type}")
        self._append_log(f"Готово за {ev.elapsed_seconds:0.1f}s")
        parts = []
        if ev.txt_path:
            parts.append(ev.txt_path)
        if ev.srt_path:
            parts.append(ev.srt_path)
        self._result_var.set("Результат: " + (" | ".join(parts) if parts else "—"))

    def _apply_error(self, ev: UiError) -> None:
        self._set_controls_enabled(True)
        self._append_log(f"Ошибка: {ev.message}")
        messagebox.showerror("Ошибка", ev.message)

    def _append_log(self, line: str) -> None:
        self._log_text.insert("end", line + "\n")
        self._log_text.see("end")
