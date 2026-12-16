import logging
import os
import socket
import sys
import threading

from collections.abc import Iterator
from contextlib import contextmanager, ExitStack
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, TextIO

from rich.console import Console
from rich.logging import RichHandler

# ==========================================================
# Constants and shared state
# ==========================================================

_EXECUTION_ID: str | None = None

DEFAULT_EXTERNAL_LOGGERS = (
    "lightning",
    "py.warnings",
)

DEFAULT_LOGGER_NAME = "earthml"
DEFAULT_LOG_FORMAT = "%(message)s"
DEFAULT_FILE_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_SHARED_CONSOLE = Console(stderr=True)

_TEXT_CONSOLE = Console(
    file=sys.stderr,
    force_terminal=False,
    color_system=None,
    width=120,
)

# ==========================================================
# Internal logging helpers
# ==========================================================

def _coerce_level(level: int | str) -> int:
    if isinstance(level, int):
        return level

    return logging.getLevelNamesMapping().get(
        level.upper(),
        logging.INFO,
    )


def _unwrap_logger(
    logger: "EarthMLLogger | logging.Logger",
) -> logging.Logger:
    if isinstance(logger, EarthMLLogger):
        return logger.raw

    return logger


def _iter_effective_handlers(
    logger: logging.Logger,
):
    seen: set[int] = set()
    current: logging.Logger | None = logger

    while current is not None:
        for handler in current.handlers:
            handler_id = id(handler)

            if handler_id in seen:
                continue

            seen.add(handler_id)
            yield handler

        if not current.propagate:
            break

        current = current.parent


def _attach_handler(
    logger: logging.Logger,
    handler: logging.Handler,
) -> None:
    if handler not in logger.handlers:
        logger.addHandler(handler)


def _detach_handler(
    logger: logging.Logger,
    handler: logging.Handler,
) -> None:
    if handler in logger.handlers:
        logger.removeHandler(handler)


def _remove_managed_handlers(
    logger: logging.Logger,
    *,
    include_file_handlers: bool = False,
) -> None:
    handlers = [
        handler
        for handler in logger.handlers
        if getattr(handler, "_earthml_managed", False)
        and (
            include_file_handlers
            or not isinstance(handler, logging.FileHandler)
        )
    ]

    for handler in handlers:
        if isinstance(handler, logging.FileHandler):
            remove_file_handler(logger, handler)
        else:
            logger.removeHandler(handler)
            handler.close()


def _render_to_text(
    *args: Any,
    sep: str = " ",
    end: str = "\n",
) -> str:
    with _TEXT_CONSOLE.capture() as capture:
        _TEXT_CONSOLE.print(
            *args,
            sep=sep,
            end=end,
        )

    return capture.get().rstrip("\n")

# ==========================================================
# Logger wrapper and rendering
# ==========================================================

class EarthMLLogger:
    """
    Small wrapper around logging.Logger with print-like output.

    Examples
    --------
    logger.print("Month", month)
    logger.print("loss:", loss)
    logger.print(rich_table)

    logger.info("Starting experiment %s", experiment_name)
    logger.warning("Missing file: %s", path)
    logger.exception("Training failed")
    """

    def __init__(
        self,
        logger: logging.Logger,
    ) -> None:
        self._logger = logger

    @property
    def raw(self) -> logging.Logger:
        return self._logger

    @property
    def name(self) -> str:
        return self._logger.name

    def print(
        self,
        *args: Any,
        sep: str = " ",
        end: str = "\n",
        level: int | str = logging.INFO,
        console: bool = True,
    ) -> None:
        """
        Print values like built-in print(), while also saving plain text
        to non-Rich handlers such as experiment log files.
        """
        log_level = _coerce_level(level)

        if not self._logger.isEnabledFor(log_level):
            return

        rendered_text = _render_to_text(
            *args,
            sep=sep,
            end=end,
        )

        has_rich_handler = False
        rich_handlers: list[RichHandler] = []
        other_handlers: list[logging.Handler] = []

        for handler in _iter_effective_handlers(self._logger):
            if isinstance(handler, RichHandler):
                has_rich_handler = True

            if handler.level > log_level:
                continue

            if isinstance(handler, RichHandler):
                rich_handlers.append(handler)
            else:
                other_handlers.append(handler)

        if console:
            if rich_handlers:
                for handler in rich_handlers:
                    handler.console.print(
                        *args,
                        sep=sep,
                        end=end,
                    )
            elif not has_rich_handler:
                _SHARED_CONSOLE.print(
                    *args,
                    sep=sep,
                    end=end,
                )

        if not rendered_text:
            return

        record = self._logger.makeRecord(
            name=self._logger.name,
            level=log_level,
            fn="",
            lno=0,
            msg="%s",
            args=(rendered_text,),
            exc_info=None,
        )

        for handler in other_handlers:
            handler.handle(record)

    def debug(
        self,
        message: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._logger.debug(
            message,
            *args,
            **kwargs,
        )

    def info(
        self,
        message: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._logger.info(
            message,
            *args,
            **kwargs,
        )

    def warning(
        self,
        message: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._logger.warning(
            message,
            *args,
            **kwargs,
        )

    def error(
        self,
        message: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._logger.error(
            message,
            *args,
            **kwargs,
        )

    def critical(
        self,
        message: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._logger.critical(
            message,
            *args,
            **kwargs,
        )

    def exception(
        self,
        message: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._logger.exception(
            message,
            *args,
            **kwargs,
        )

    def log(
        self,
        level: int | str,
        message: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._logger.log(
            _coerce_level(level),
            message,
            *args,
            **kwargs,
        )

    def is_enabled_for(
        self,
        level: int | str,
    ) -> bool:
        return self._logger.isEnabledFor(
            _coerce_level(level)
        )


def log_renderable(
    renderable: Any,
    *,
    logger: "EarthMLLogger | logging.Logger | None" = None,
    level: int | str = logging.INFO,
) -> None:
    logger = logger or get_logger()

    EarthMLLogger(_unwrap_logger(logger)).print(
        renderable,
        level=level,
    )

# ==========================================================
# Logger configuration
# ==========================================================

def configure_logging(
    *,
    level: int | str = logging.INFO,
    logger_name: str = DEFAULT_LOGGER_NAME,
    console: Console | None = None,
    show_time: bool = False,
    show_level: bool = False,
    show_path: bool = False,
    console_markup: bool = True,
    capture_warnings: bool = True,
) -> EarthMLLogger:
    """
    Configure the shared EarthML console logger.

    Call this once near the start of the application.
    """
    console_level = _coerce_level(level)

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    _remove_managed_handlers(logger)

    console_handler = RichHandler(
        console=console or _SHARED_CONSOLE,
        markup=console_markup,
        rich_tracebacks=True,
        show_time=show_time,
        show_level=show_level,
        show_path=show_path,
    )

    console_handler.setLevel(console_level)

    console_handler.setFormatter(
        logging.Formatter(
            DEFAULT_LOG_FORMAT,
            datefmt=DEFAULT_DATE_FORMAT,
        )
    )

    console_handler._earthml_managed = True

    logger.addHandler(console_handler)

    if capture_warnings:
        logging.captureWarnings(True)

    return EarthMLLogger(logger)


def get_logger(
    name: str | None = None,
) -> EarthMLLogger:
    """
    Return an EarthMLLogger.

    configure_logging() should normally be called once before this.
    """
    return EarthMLLogger(
        logging.getLogger(name or DEFAULT_LOGGER_NAME)
    )

# ==========================================================
# File handler management
# ==========================================================

def add_file_handler(
    logger: EarthMLLogger | logging.Logger,
    log_file: str | Path,
    *,
    level: int | str = logging.DEBUG,
    mode: str = "a",
    external_loggers: Iterable[str] = (),
) -> logging.FileHandler:
    """
    Add an experiment file handler.

    The same handler can optionally be attached to external logger
    hierarchies, for example Lightning:

        add_file_handler(
            logger,
            log_file,
            external_loggers=("lightning.pytorch",),
        )

    External logger names are stored on the handler so that
    remove_file_handler() can detach them automatically.
    """
    raw_logger = _unwrap_logger(logger)

    log_path = Path(log_file)
    log_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    resolved_path = str(log_path.resolve())

    for existing_handler in raw_logger.handlers:
        existing_path = getattr(
            existing_handler,
            "_earthml_file_path",
            None,
        )

        if existing_path != resolved_path:
            continue

        if not isinstance(
            existing_handler,
            logging.FileHandler,
        ):
            raise TypeError(
                f"Existing handler for {log_path} "
                "is not a FileHandler"
            )

        # Attach any newly requested external loggers as well.
        attached_loggers = set(
            getattr(
                existing_handler,
                "_earthml_external_loggers",
                (),
            )
        )

        for logger_name in external_loggers:
            external_logger = logging.getLogger(logger_name)

            _attach_handler(
                external_logger,
                existing_handler,
            )

            attached_loggers.add(logger_name)

        existing_handler._earthml_external_loggers = tuple(
            sorted(attached_loggers)
        )

        return existing_handler

    file_handler = logging.FileHandler(
        log_path,
        mode=mode,
        encoding="utf-8",
    )

    file_handler.setLevel(
        _coerce_level(level)
    )

    file_handler.setFormatter(
        logging.Formatter(
            DEFAULT_FILE_FORMAT,
            datefmt=DEFAULT_DATE_FORMAT,
        )
    )

    file_handler._earthml_managed = True
    file_handler._earthml_file_path = resolved_path
    file_handler._earthml_external_loggers = tuple(
        dict.fromkeys(external_loggers)
    )

    raw_logger.addHandler(file_handler)

    for logger_name in file_handler._earthml_external_loggers:
        external_logger = logging.getLogger(logger_name)

        _attach_handler(
            external_logger,
            file_handler,
        )

    return file_handler


def attach_file_handler(
    handler: logging.FileHandler,
    *logger_names: str,
) -> None:
    """
    Attach an existing EarthML file handler to additional logger
    hierarchies.

    Example
    -------
    attach_file_handler(
        file_handler,
        "lightning.pytorch",
    )
    """
    attached_loggers = set(
        getattr(
            handler,
            "_earthml_external_loggers",
            (),
        )
    )

    for logger_name in logger_names:
        logger = logging.getLogger(logger_name)

        _attach_handler(
            logger,
            handler,
        )

        attached_loggers.add(logger_name)

    handler._earthml_external_loggers = tuple(
        sorted(attached_loggers)
    )


def detach_file_handler(
    handler: logging.FileHandler,
    *logger_names: str,
) -> None:
    """
    Detach an existing file handler from selected external loggers.

    The handler itself remains open.
    """
    attached_loggers = set(
        getattr(
            handler,
            "_earthml_external_loggers",
            (),
        )
    )

    for logger_name in logger_names:
        logger = logging.getLogger(logger_name)

        _detach_handler(
            logger,
            handler,
        )

        attached_loggers.discard(logger_name)

    handler._earthml_external_loggers = tuple(
        sorted(attached_loggers)
    )


def remove_file_handler(
    logger: EarthMLLogger | logging.Logger,
    handler: logging.FileHandler,
) -> None:
    """
    Remove and close an experiment file handler.

    Any external logger hierarchies attached through add_file_handler()
    or attach_file_handler() are detached automatically before the
    handler is closed.
    """
    raw_logger = _unwrap_logger(logger)

    external_loggers = tuple(
        getattr(
            handler,
            "_earthml_external_loggers",
            (),
        )
    )

    for logger_name in external_loggers:
        external_logger = logging.getLogger(logger_name)

        _detach_handler(
            external_logger,
            handler,
        )

    _detach_handler(
        raw_logger,
        handler,
    )

    handler.close()

# ==========================================================
# Execution identification
# ==========================================================

def get_execution_id() -> str:
    global _EXECUTION_ID

    if _EXECUTION_ID is None:
        timestamp = datetime.now().strftime(
            "%Y%m%dT%H%M%S_%f"
        )

        job_id = os.environ.get("LSB_JOBID")
        job_index = os.environ.get("LSB_JOBINDEX")

        parts = []

        if job_id:
            parts.append(f"job{job_id}")

        if job_index and job_index != "0":
            parts.append(f"task{job_index}")

        parts.extend(
            (
                timestamp,
                socket.gethostname().split(".")[0],
                str(os.getpid()),
            )
        )

        _EXECUTION_ID = "_".join(parts)

    return _EXECUTION_ID

def link_job_log(
    directory: str | Path,
) -> Path | None:
    """Link the scheduler job log into the application log directory."""
    job_log = os.environ.get("EARTHML_JOB_LOG")

    if not job_log:
        return None

    source = Path(job_log).resolve()

    if not source.is_file():
        return None

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    link = directory / source.name

    if link.is_symlink() and link.resolve() == source:
        return link

    if link.exists() or link.is_symlink():
        raise FileExistsError(
            f"Cannot create job log link: {link}"
        )

    link.symlink_to(source)

    return link

# ==========================================================
# Python stream capture
# ==========================================================

class _TeeStream:
    def __init__(
        self,
        stream: TextIO,
        log_stream: TextIO,
        lock: threading.RLock,
    ) -> None:
        self._stream = stream
        self._log_stream = log_stream
        self._lock = lock

    def write(self, text: str) -> int:
        with self._lock:
            self._stream.write(text)
            self._log_stream.write(text)
            self._log_stream.flush()

        return len(text)

    def flush(self) -> None:
        with self._lock:
            self._stream.flush()
            self._log_stream.flush()

    def isatty(self) -> bool:
        return self._stream.isatty()

    def fileno(self) -> int:
        return self._stream.fileno()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


@contextmanager
def capture_output(
    log_file: str | Path,
    *,
    mode: str = "a",
) -> Iterator[None]:
    """Duplicate Python stdout/stderr to a text file.

    Process-global stream redirection; not safe for concurrent scopes.
    Native file-descriptor writes and child processes are not guaranteed
    to be captured. Use an outer job transcript for those outputs.
    """
    log_path = Path(log_file)

    log_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    stdout = sys.stdout
    stderr = sys.stderr

    lock = threading.RLock()

    with log_path.open(
        mode=mode,
        encoding="utf-8",
        buffering=1,
    ) as log_stream:
        sys.stdout = _TeeStream(
            stdout,
            log_stream,
            lock,
        )

        sys.stderr = _TeeStream(
            stderr,
            log_stream,
            lock,
        )

        try:
            yield

        finally:
            sys.stdout = stdout
            sys.stderr = stderr
            log_stream.flush()

# ==========================================================
# Scoped logging
# ==========================================================

@contextmanager
def file_logging(
    logger: EarthMLLogger | logging.Logger,
    log_file: str | Path,
    *,
    level: int | str = logging.DEBUG,
    mode: str = "a",
    external_loggers: Iterable[str] = DEFAULT_EXTERNAL_LOGGERS,
) -> Iterator[logging.FileHandler]:
    raw_logger = _unwrap_logger(logger)

    existing_handlers = {
        handler: set(
            getattr(handler, "_earthml_external_loggers", ())
        )
        for handler in raw_logger.handlers
    }

    handler = add_file_handler(
        logger,
        log_file,
        level=level,
        mode=mode,
        external_loggers=external_loggers,
    )

    owns_handler = handler not in existing_handlers

    try:
        yield handler

    finally:
        if owns_handler:
            remove_file_handler(logger, handler)
        else:
            added_loggers = set(
                getattr(handler, "_earthml_external_loggers", ())
            ) - existing_handlers[handler]

            # The owning logger must remain attached.
            added_loggers.discard(raw_logger.name)

            detach_file_handler(handler, *added_loggers)


@contextmanager
def logging_scope(
    logger: EarthMLLogger | logging.Logger,
    directory: str | Path,
    *,
    name: str = "run",
    level: int | str = logging.DEBUG,
    cumulative: bool = True,
    execution_specific: bool = True,
    capture_streams: bool = False,
    external_loggers: Iterable[str] = DEFAULT_EXTERNAL_LOGGERS,
) -> Iterator[None]:
    """Keep cumulative and execution-specific logs active within a scope.

    Nested scopes are intended for sequential use in the same process.
    Raw Python stream output is optional and stored separately.
    """
    external_loggers = tuple(external_loggers)
    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    execution_id = get_execution_id()

    with ExitStack() as stack:
        if cumulative:
            stack.enter_context(
                file_logging(
                    logger,
                    directory / f"{name}.log",
                    level=level,
                    external_loggers=external_loggers,
                )
            )

        if execution_specific:
            stack.enter_context(
                file_logging(
                    logger,
                    directory / f"{name}_{execution_id}.log",
                    level=level,
                    external_loggers=external_loggers,
                )
            )

        if capture_streams:
            stack.enter_context(
                capture_output(
                    directory / f"{name}_{execution_id}.out",
                )
            )

        try:
            yield

        except BaseException:
            _unwrap_logger(logger).exception(
                "%s execution interrupted or failed",
                name,
            )
            raise
