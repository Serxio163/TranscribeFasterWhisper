from __future__ import annotations

import os
import sys

if __package__ is None and __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from whisper_app.gui import WhisperTranscriberApp


def main() -> None:
    WhisperTranscriberApp().run()


if __name__ == "__main__":
    main()
