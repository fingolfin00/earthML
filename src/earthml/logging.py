from typing import Any, Iterable, Literal, get_args
from collections.abc import Iterator

import logging
import os
import socket
import sys

from contextlib import contextmanager, ExitStack
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

# ==========================================================
# Constants and shared state
# ==========================================================

LoggingMode = Literal[
    "auto",
    "interactive",
    "batch",
    "debug",
]

Diagnostic = Literal[
    "normalization",
    "month_sampler",
]

DiagnosticSelection = Iterable[Diagnostic] | Literal["all", "none"]

ResolvedLoggingMode = Literal[
    "interactive",
    "batch",
    "debug",
]

_LOGGING_MODE: ResolvedLoggingMode | None = None

_DIAGNOSTICS: frozenset[Diagnostic] = frozenset()

_ACTIVE_LOG_PATH: Path | None = None

_EXECUTION_ID: str | None = None

DEFAULT_EXTERNAL_LOGGERS = (
    "lightning",
    "py.warnings",
)

AVAILABLE_DIAGNOSTICS = frozenset(get_args(Diagnostic))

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

    levels = logging.getLevelNamesMapping()

    if level.upper() not in levels:
        raise ValueError(f"Unsupported logging level: {level!r}")

    return levels[level.upper()]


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

        if not other_handlers:
            return

        rendered_text = _render_to_text(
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
# Logging mode
# ==========================================================

def resolve_logging_mode(
    mode: LoggingMode = "auto",
) -> ResolvedLoggingMode:

    if mode == "auto":
        if os.environ.get("LSB_JOBID"):
            return "batch"

        if not sys.stderr.isatty():
            return "batch"

        return "interactive"

    if mode not in ("interactive", "batch", "debug"):
        raise ValueError(f"Unsupported logging mode: {mode!r}")

    return mode

def get_logging_mode() -> ResolvedLoggingMode:
    return _LOGGING_MODE or resolve_logging_mode()

def interactive_logging() -> bool:
    return get_logging_mode() == "interactive"

# ==========================================================
# Logging diagnostics
# ==========================================================

def resolve_diagnostics(
    diagnostics: DiagnosticSelection = (),
) -> frozenset[Diagnostic]:

    if diagnostics == "all":
        return AVAILABLE_DIAGNOSTICS

    if diagnostics == "none":
        return frozenset()

    if isinstance(diagnostics, str):
        raise ValueError(
            f"Unsupported diagnostic selection: {diagnostics!r}"
        )

    selected = frozenset(diagnostics)

    unknown = selected - AVAILABLE_DIAGNOSTICS

    if unknown:
        raise ValueError(
            f"Unsupported diagnostics: {sorted(unknown)}. "
            f"Available diagnostics: {sorted(AVAILABLE_DIAGNOSTICS)}"
        )

    return selected

def get_diagnostics() -> frozenset[Diagnostic]:
    return _DIAGNOSTICS

def diagnostic_enabled(
    name: Diagnostic,
) -> bool:
    if name not in AVAILABLE_DIAGNOSTICS:
        raise ValueError(f"Unknown diagnostic: {name!r}")

    return name in get_diagnostics()

# ==========================================================
# Logger configuration
# ==========================================================

def configure_logging(
    *,
    mode: LoggingMode = "auto",
    diagnostics: DiagnosticSelection = (),
    level: int | str | None = None,
    logger_name: str = DEFAULT_LOGGER_NAME,
    console: Console | None = None,
    show_time: bool | None = None,
    show_level: bool | None = None,
    show_path: bool = False,
    console_markup: bool = True,
    capture_warnings: bool = True,
) -> EarthMLLogger:

    global _LOGGING_MODE, _DIAGNOSTICS

    resolved_mode = resolve_logging_mode(mode)
    resolved_diagnostics = resolve_diagnostics(diagnostics)

    _LOGGING_MODE = resolved_mode
    _DIAGNOSTICS = resolved_diagnostics

    interactive = interactive_logging()

    if level is None:
        level = (
            logging.DEBUG
            if _LOGGING_MODE == "debug"
            else logging.INFO
        )

    console_level = _coerce_level(level)

    logger = logging.getLogger(logger_name)
    logger.setLevel(console_level)
    logger.propagate = False

    _remove_managed_handlers(logger)

    if console is None:
        console = (
            _SHARED_CONSOLE
            if interactive
            else Console(
                stderr=True,
                force_terminal=False,
                color_system=None,
                width=120,
            )
        )

    if interactive:
        console_handler = RichHandler(
            console=console or _SHARED_CONSOLE,
            markup=console_markup,
            rich_tracebacks=True,
            show_time=False if show_time is None else show_time,
            show_level=False if show_level is None else show_level,
            show_path=show_path,
        )

        console_handler.setFormatter(
            logging.Formatter(DEFAULT_LOG_FORMAT)
        )

    else:
        console_handler = logging.StreamHandler(sys.stderr)

    console_handler.setFormatter(
        logging.Formatter(
            DEFAULT_FILE_FORMAT,
            datefmt=DEFAULT_DATE_FORMAT,
        )
    )

    console_handler.setLevel(console_level)

    console_handler._earthml_managed = True

    logger.addHandler(console_handler)

    if capture_warnings:
        logging.captureWarnings(True)

    if _DIAGNOSTICS:
        logger.info(
            "Enabled diagnostics: %s",
            ", ".join(sorted(_DIAGNOSTICS)),
        )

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
    level: int | str = logging.INFO,
    mode: str = "a",
) -> logging.FileHandler:

    raw_logger = _unwrap_logger(logger)

    log_path = Path(log_file).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    for handler in raw_logger.handlers:
        if (
            isinstance(handler, logging.FileHandler)
            and handler.baseFilename == str(log_path)
        ):
            return handler

    handler = logging.FileHandler(
        log_path,
        mode=mode,
        encoding="utf-8",
    )

    handler.setLevel(_coerce_level(level))

    handler.setFormatter(
        logging.Formatter(
            DEFAULT_FILE_FORMAT,
            datefmt=DEFAULT_DATE_FORMAT,
        )
    )

    handler._earthml_managed = True

    raw_logger.addHandler(handler)

    return handler


def remove_file_handler(
    logger: EarthMLLogger | logging.Logger,
    handler: logging.FileHandler,
) -> None:

    raw_logger = _unwrap_logger(logger)

    raw_logger.removeHandler(handler)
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


def link_execution_log(
    directory: str | Path,
    source: str | Path,
) -> Path:
    """Link the canonical execution log into another directory."""

    source = Path(source).resolve()

    if not source.is_file():
        raise FileNotFoundError(source)

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)

    link = directory / source.name

    if link == source:
        return source

    try:
        link.symlink_to(source)

    except FileExistsError:
        if not (
            link.is_symlink()
            and link.resolve() == source
        ):
            raise FileExistsError(
                f"Cannot create execution log link: {link}"
            )

    return link

# ==========================================================
# Scoped logging
# ==========================================================

@contextmanager
def file_logging(
    logger: EarthMLLogger | logging.Logger,
    log_file: str | Path,
    *,
    level: int | str = logging.INFO,
    mode: str = "a",
) -> Iterator[logging.FileHandler]:

    raw_logger = _unwrap_logger(logger)
    existing_handlers = set(raw_logger.handlers)

    handler = add_file_handler(
        logger,
        log_file,
        level=level,
        mode=mode,
    )

    owns_handler = handler not in existing_handlers

    try:
        yield handler

    finally:
        if owns_handler:
            remove_file_handler(logger, handler)


@contextmanager
def logging_scope(
    logger: EarthMLLogger | logging.Logger,
    directory: str | Path,
    *,
    name: str = "run",
    level: int | str | None = None,
    external_loggers: Iterable[str] = DEFAULT_EXTERNAL_LOGGERS,
) -> Iterator[None]:
    """
    Maintain one canonical log per execution.

    The outermost scope owns the execution log.
    Nested scopes link to the same log.

    When EARTHML_JOB_LOG is defined, the shell owns
    the transcript and Python does not duplicate it.
    """

    global _ACTIVE_LOG_PATH

    raw_logger = _unwrap_logger(logger)
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------
    # Nested scope
    # ----------------------------------------------------------

    if _ACTIVE_LOG_PATH is not None:
        link_execution_log(directory, _ACTIVE_LOG_PATH)
        yield
        return

    # ----------------------------------------------------------
    # Outermost scope
    # ----------------------------------------------------------

    external_log = os.environ.get("EARTHML_JOB_LOG")

    if level is None:
        level = raw_logger.getEffectiveLevel()

    with ExitStack() as stack:

        if external_log:
            # The scheduler shell already captures stdout/stderr.
            log_path = Path(external_log).resolve()

            link_execution_log(directory, log_path)

        else:
            # Local execution: one persistent structured log.
            log_path = (
                directory
                / f"{name}_{get_execution_id()}.log"
            )

            stack.enter_context(
                file_logging(
                    logger,
                    log_path,
                    level=level,
                )
            )

        stack.enter_context(
            route_external_loggers(
                logger,
                external_loggers,
            )
        )

        _ACTIVE_LOG_PATH = log_path

        try:
            yield

        except BaseException:
            # For scheduler jobs, the unhandled Python traceback
            # is already captured by the shell.
            if not external_log:
                raw_logger.exception(
                    "%s execution interrupted or failed",
                    name,
                )

            raise

        finally:
            _ACTIVE_LOG_PATH = None


@contextmanager
def route_external_loggers(
    logger: EarthMLLogger | logging.Logger,
    logger_names: Iterable[str],
) -> Iterator[None]:

    raw_logger = _unwrap_logger(logger)

    handlers = list(raw_logger.handlers)
    saved = {}

    try:
        for name in dict.fromkeys(logger_names):
            external = logging.getLogger(name)

            if external is raw_logger:
                continue

            saved[external] = (
                list(external.handlers),
                external.level,
                external.propagate,
            )

            external.handlers = handlers.copy()
            external.setLevel(raw_logger.level)
            external.propagate = False

        yield

    finally:
        for external, state in saved.items():
            handlers, level, propagate = state

            external.handlers = handlers
            external.setLevel(level)
            external.propagate = propagate
