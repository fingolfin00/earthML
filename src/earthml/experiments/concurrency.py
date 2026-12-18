"""
Coordination of experiment configurations and task writers.

Lock order: configuration initialization mutex (when needed), configuration
lease, individual task lock. Consolidation takes the lease exclusively and
never acquires an individual task lock. Do not nest configuration leases.
"""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

from ..base import (
    Settings,
    file_lock,
)
from ..logging import get_logger


def validate_configuration(
    s: Settings,
) -> None:
    """Require the existing scientific configuration to match, under a lease"""
    if not s.config_path.is_file():
        raise FileNotFoundError(f"Training config missing: {s.config_path}")

    differences = s.check_existing_config()
    if differences:
        raise RuntimeError(
            f"Scientific configuration differs at {s.config_path}: {differences}. "
            "Choose a new experiment output directory (e.g. extra_suffix_folder). "
            "force_retrain reruns the same scientific configuration; "
            "it does not replace a different one."
        )

def validate_uninitialized_configuration(
    s: Settings,
) -> None:
    """Reject existing experiment artifacts without a saved configuration"""

    if any(
        path.is_dir()
        for path in s.exp_dir.glob("exp_*")
    ) or any(
        (s.exp_dir / name).exists()
        for name in (
            "consolidation_complete",
            "tensorboard",
        )
    ) or any(
        s.output_dir.glob("*.zarr")
    ):
        raise RuntimeError(f"Missing config.json with existing artifacts: {s.exp_dir}")
    

@contextmanager
def configuration_scope(
    s: Settings,
    *,
    initialize: bool = False,
    exclusive: bool = False,
    timeout: float | None = None,
) -> Iterator[None]:
    """
    Hold a shared task lease or exclusive consolidation/custom lease.

    The short initialization mutex avoids the shared-to-exclusive upgrade
    deadlock and allows concurrent first-time workers to enter as soon as
    config.json exists. Once published, the configuration is immutable for
    cooperating workflows. Directory creation and validation precede writes.
    """
    lock_dir = s.exp_dir / ".locks"
    lease_path = lock_dir / "configuration.lock"
    logger = get_logger()

    if initialize and exclusive:
        raise ValueError("Initialization is only supported for task workflows")

    with ExitStack() as stack:
        if initialize:
            with file_lock(lock_dir / "initialize.lock", timeout=timeout):
                if not s.config_path.is_file():
                    with file_lock(lease_path, timeout=timeout):
                        if not s.config_path.is_file():
                            validate_uninitialized_configuration(s)
                            s.make_dirs()
                            s.save_config()

                logger.debug("Acquiring shared configuration lease: %s", lease_path)

                stack.enter_context(
                    file_lock(
                        lease_path,
                        shared=True,
                        timeout=timeout,
                    )
                )

                validate_configuration(s)

                s.make_dirs()
        else:
            logger.debug(
                "Acquiring %s configuration lease: %s",
                "exclusive" if exclusive else "shared",
                lease_path,
            )

            stack.enter_context(
                file_lock(
                    lease_path,
                    shared=not exclusive,
                    timeout=timeout,
                )
            )

            validate_configuration(s)

        logger.debug("Acquired configuration lease: %s", lease_path)

        yield
