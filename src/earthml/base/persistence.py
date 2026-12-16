from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import errno
import fcntl
import os
import threading
from uuid import uuid4
import time


# POSIX record locks belong to the process, not the descriptor. Opening and
# closing a second descriptor for an already locked inode can release its lock.
# Reject duplicate acquisitions within this process before opening the file.
_registry_guard = threading.Lock()
_active_inodes: dict[tuple[int, int], int] = {}


def _after_fork() -> None:
    global _registry_guard, _active_inodes
    # Record locks are not inherited
    # Close the child's copies of our descriptors without unlocking anything in the parent
    for fd in _active_inodes.values():
        os.close(fd)

    _registry_guard = threading.Lock()
    _active_inodes = {}


os.register_at_fork(after_in_child=_after_fork)


@contextmanager
def file_lock(
    path: str | Path,
    *,
    shared: bool = False,
    timeout: float | None = None,
) -> Iterator[None]:
    """
    Advisory lock on a persistent file, not on its existence.

    All cooperating processes must use the same path/inode. Never unlink
    lock files while any process could use them. Do not nest or concurrently
    acquire the same inode in one process, even in shared mode. Such attempts through this helper raise RuntimeError.
    Do not open/close the lock file independently while holding the lock.
    Intended for Linux/macOS filesystems with working POSIX record locks.
    Lock files must not be renamed, replaced, or removed during use.
    """
    if timeout is not None and timeout < 0:
        raise ValueError("timeout must be non-negative")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    owner_pid = os.getpid()
    with _registry_guard:
        try:
            st = path.stat()
        except FileNotFoundError:
            pass
        else:
            if (st.st_dev, st.st_ino) in _active_inodes:
                raise RuntimeError(f"Lock already active in this process: {path}")

        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
        st = os.fstat(fd)
        key = (st.st_dev, st.st_ino)
        # With stable lock paths, the check above prevents duplicate opens
        _active_inodes[key] = fd
    operation = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    acquired = False

    try:
        if timeout is None:
            fcntl.lockf(fd, operation)
        else:
            deadline = time.monotonic() + timeout
            while True:
                try:
                    fcntl.lockf(fd, operation | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN):
                        raise
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"Timed out acquiring lock: {path}") from exc
                    time.sleep(min(0.1, remaining))

        acquired = True
        yield

    finally:
        if os.getpid() == owner_pid:
            with _registry_guard:
                try:
                    if acquired:
                        fcntl.lockf(fd, fcntl.LOCK_UN)
                finally:
                    try:
                        os.close(fd)
                    finally:
                        _active_inodes.pop(key, None)


def atomic_write_text(path: str | Path, text: str) -> None:
    """
    Publish a complete text file via same-directory os.replace.

    The caller must coordinate competing writers. The previous file remains
    visible if writing or flushing the temporary file fails.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            if path.exists():
                os.fchmod(f.fileno(), path.stat().st_mode & 0o777)
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)

    finally:
        temp.unlink(missing_ok=True)
