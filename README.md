# Whisper Transcription EXE (Windows)

Локальная транскрибация аудио/видео в TXT/SRT через `faster-whisper` с минимальным GUI (tkinter).

## Запуск из исходников

1. Установите Python 3.10+.
2. Создайте и активируйте виртуальное окружение.
3. Установите зависимости:

   ```powershell
   pip install -r requirements.txt
   ```

4. Запустите приложение:

   ```powershell
   python -m whisper_app.main
   ```

При первом запуске выбранная модель будет скачана в кэш.

## Сборка EXE

1. Установите зависимости (см. выше).
2. Запустите сборку:

   ```powershell
   .\build_exe.bat
   ```

EXE появится в `dist\WhisperTranscriber.exe`.
`build_exe.bat` создаёт изолированное окружение `.venv_build` для сборки.

## Где хранятся модели

По умолчанию приложение сохраняет модели в:

`%LOCALAPPDATA%\WhisperTranscriber\models`
