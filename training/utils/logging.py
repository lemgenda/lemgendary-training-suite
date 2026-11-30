"""Logging subsystem and ForceTTY stream wrapper for LemGendary Model Training Suite."""

import logging
import sys
import threading
from pathlib import Path
from typing import IO, Any, TextIO


class ForceTTY:
    """Stream wrapper forcing isatty() to True so terminal and notebook progress bars render.

    Maintains thread-safe newline separation so background logs (such as Kaggle Hub
    uploads) never splice onto an active carriage-returned progress bar.
    """

    def __init__(self, stream: IO[str] | TextIO) -> None:
        self.stream: Any = stream
        self._lock = threading.Lock()
        self._in_cr_line = False

    def _write_raw(self, payload: str | bytes) -> int:
        """Write raw payload to the underlying stream bridging text or bytes mode."""
        try:
            if isinstance(payload, str):
                return int(self.stream.write(payload))
            return int(self.stream.write(payload))
        except TypeError:
            if isinstance(payload, (bytes, bytearray)):
                return int(self.stream.write(payload.decode("utf-8", errors="replace")))
            encoded = payload.encode("utf-8")
            return int(self.stream.write(encoded))

    def write(self, data: str | bytes) -> int:
        """Write data to the wrapped stream with carriage-return line boundary protection."""
        if not data:
            return 0
        with self._lock:
            if isinstance(data, (bytes, bytearray)):
                is_cr_start = data.startswith(b"\r")
                is_nl_end = data.endswith(b"\n")
                starts_with_break = data.startswith((b"\r", b"\n"))
                newline_break: str | bytes = b"\n"
            else:
                is_cr_start = data.startswith("\r")
                is_nl_end = data.endswith("\n")
                starts_with_break = data.startswith(("\r", "\n"))
                newline_break = "\n"

            # If an in-place carriage return line is active and a non-CR log/print arrives,
            # break to a new line first so the incoming message does not overwrite or splice.
            if self._in_cr_line and not starts_with_break:
                self._write_raw(newline_break)
                self._in_cr_line = False

            # Track whether the stream is currently resting on an active carriage return line
            if is_cr_start and not is_nl_end:
                self._in_cr_line = True
            elif is_nl_end:
                self._in_cr_line = False

            return self._write_raw(data)

    def flush(self) -> None:
        """Flush the wrapped stream."""
        with self._lock:
            self.stream.flush()

    def isatty(self) -> bool:
        """Always report a TTY so progress bars render in place."""
        return True

    def __getattr__(self, attr: str) -> Any:
        return getattr(self.stream, attr)


def install_force_tty() -> None:
    """Wrap sys.stdout and sys.stderr with ForceTTY if not already wrapped."""
    if not isinstance(sys.stdout, ForceTTY):
        sys.stdout = ForceTTY(sys.stdout)
    if not isinstance(sys.stderr, ForceTTY):
        sys.stderr = ForceTTY(sys.stderr)

    # Attach ForceTTY to kagglehub handlers if already imported
    if "kagglehub" in sys.modules:
        _bind_kagglehub_logger()


def _bind_kagglehub_logger() -> None:
    """Ensure kagglehub console handler outputs to the ForceTTY wrapper."""
    kh_logger = logging.getLogger("kagglehub")
    for h in list(kh_logger.handlers):
        if isinstance(h, logging.StreamHandler):
            h.stream = sys.stdout


def setup_logging(
    log_file: Path | str | None = None,
    verbose: bool = False,
    logger_name: str = "lemtrain",
) -> logging.Logger:
    """Configure structured logger with console stream and optional file logging."""
    logger = logging.getLogger(logger_name)
    level = logging.DEBUG if verbose else logging.INFO
    logger.setLevel(level)

    # Avoid duplicate handlers on re-configuration
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        file_path = Path(log_file).resolve()
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(file_path), encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger
