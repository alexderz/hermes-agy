"""Transient systemd scope OOM isolation for ``agy acp`` children on Linux.

Wraps ``agy acp`` spawns in ``systemd-run --user --scope`` with
``MemoryAccounting=yes``, an optional per-scope ``MemoryMax``, and
``choom -n 1000`` so a runaway child process inside a delegated Antigravity
session is OOM-killed inside its own scope instead of tripping the host
service's OOM policy or evicting sibling services.

Stdlib-only (no private Hermes core imports). Gracefully degrades to a no-op
on non-Linux platforms or when the user systemd manager / D-Bus session bus is
unavailable.
"""

from __future__ import annotations

import logging
import os
import platform
import re
import shutil
import stat
import subprocess
import threading
import time
import uuid
from collections.abc import Sequence
from pathlib import Path

__all__ = [
    "build_scope_argv",
    "default_child_memory_max_mb",
    "enclosing_cgroup_memory_max_bytes",
    "invalidate_probe_if_bus_lost",
    "list_agy_scope_units",
    "parse_agy_scope_owner_pid",
    "probe_scope_available",
    "reset_state_for_tests",
    "resolve_child_memory_max_bytes",
    "stop_scope_unit",
    "sweep_dead_agy_scopes",
    "sweep_dead_agy_scopes_once",
    "systemd_user_bus_env",
    "wrap_spawn_if_enabled",
]

logger = logging.getLogger(__name__)

_IS_LINUX = platform.system() == "Linux"
_SCOPE_PREFIX = "hermes-agy"
_AGY_SCOPE_RE = re.compile(r"^hermes-agy-(\d+)-[A-Za-z0-9_-]+\.scope$")

_SCOPE_PROBE_TTL_SECONDS = 60.0
_CHILD_OOM_SCORE_ADJ = 1000
_MIB = 1024 * 1024
_MIN_MEMORY_MAX_MB = 64
_MIN_MEMORY_MAX_BYTES = _MIN_MEMORY_MAX_MB * _MIB
_DEFAULT_MIN_MEMORY_MAX_MB = 2048
_DEFAULT_MAX_MEMORY_MAX_MB = 6144
_FALLBACK_MEMORY_MAX_MB = 2048

_SCOPE_PROBE_LOCK = threading.Lock()
_SCOPE_AVAILABLE: bool | None = None
_SCOPE_PROBED_AT: float = 0.0
# systemd >= 254 expands ``$$``/``${X}`` in ``--scope`` argv unless disabled;
# older systemd-run rejects the flag, so the probe drops it on rejection.
_SCOPE_NO_EXPAND: bool = True
_OOM_PREFERENCE_PREFIX: list[str] = []
_WARNED_DEGRADED: set[str] = set()

_ORPHAN_SWEEP_LOCK = threading.Lock()
_ORPHAN_SWEEP_DONE: bool = False


def reset_state_for_tests() -> None:
    """Reset cached probe and orphan-sweep state for isolated unit tests."""
    global _SCOPE_AVAILABLE, _SCOPE_PROBED_AT, _SCOPE_NO_EXPAND
    global _OOM_PREFERENCE_PREFIX, _ORPHAN_SWEEP_DONE
    with _SCOPE_PROBE_LOCK:
        _SCOPE_AVAILABLE = None
        _SCOPE_PROBED_AT = 0.0
        _SCOPE_NO_EXPAND = True
        _OOM_PREFERENCE_PREFIX = []
        _WARNED_DEGRADED.clear()
    with _ORPHAN_SWEEP_LOCK:
        _ORPHAN_SWEEP_DONE = False


def _warn_once(key: str, message: str, *args: object) -> None:
    if key in _WARNED_DEGRADED:
        return
    _WARNED_DEGRADED.add(key)
    logger.warning(message, *args)


def _default_user_runtime_dir() -> Path:
    """Return ``/run/user/<uid>``; factored out so tests can point at a temp dir."""
    return Path(f"/run/user/{os.getuid()}")


def _secure_user_runtime_dir(path: Path) -> bool:
    """Accept only an absolute, owned, non-group/world-writable real directory."""
    try:
        metadata = path.lstat()
        return (
            path.is_absolute()
            and stat.S_ISDIR(metadata.st_mode)
            and metadata.st_uid == os.getuid()
            and (metadata.st_mode & 0o022) == 0
        )
    except OSError:
        return False


def systemd_user_bus_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of *base_env* populated with a verified user D-Bus address.

    System-level services running as an unprivileged user often lack login
    session environment variables even when lingering is enabled. Derives
    ``XDG_RUNTIME_DIR`` and ``DBUS_SESSION_BUS_ADDRESS`` only after validating
    directory and socket ownership/permissions via ``lstat``. Never mutates
    ``os.environ`` or *base_env*.
    """
    env = dict(os.environ if base_env is None else base_env)
    if not _IS_LINUX:
        return env
    configured = env.get("XDG_RUNTIME_DIR")
    if configured and _secure_user_runtime_dir(Path(configured)):
        runtime_dir = Path(configured)
    else:
        runtime_dir = _default_user_runtime_dir()
        if not _secure_user_runtime_dir(runtime_dir):
            return env

    bus_path = runtime_dir / "bus"
    try:
        bus_meta = bus_path.lstat()
    except OSError:
        return env
    if not stat.S_ISSOCK(bus_meta.st_mode) or bus_meta.st_uid != os.getuid():
        return env

    env["XDG_RUNTIME_DIR"] = str(runtime_dir)
    env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus_path}"
    return env


def enclosing_cgroup_memory_max_bytes() -> int | None:
    """Tightest finite cgroup-v2 ``memory.max`` on this process or any ancestor."""
    if not _IS_LINUX:
        return None
    root = Path("/sys/fs/cgroup")
    try:
        lines = Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return None
    relative = next((line[3:].lstrip("/") for line in lines if line.startswith("0::")), None)
    if relative is None:
        return None
    leaf = root / relative
    limits: list[int] = []
    for directory in (leaf, *leaf.parents):
        if not directory.is_relative_to(root):
            break
        try:
            raw_limit = (directory / "memory.max").read_text(encoding="utf-8-sig").strip()
        except (OSError, ValueError):
            continue
        if raw_limit.isdigit():
            parsed = int(raw_limit)
            if parsed >= _MIN_MEMORY_MAX_BYTES:
                limits.append(parsed)
    return min(limits) if limits else None


def default_child_memory_max_mb() -> int:
    """Default per-child ``MemoryMax`` in MiB: ``min(6144, max(2048, ram_mb // 4))``."""
    try:
        pages = int(os.sysconf("SC_PHYS_PAGES"))
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        physical_mb = (pages * page_size) // _MIB
    except (AttributeError, OSError, TypeError, ValueError):
        return _FALLBACK_MEMORY_MAX_MB
    if physical_mb <= 0:
        return _FALLBACK_MEMORY_MAX_MB
    return min(_DEFAULT_MAX_MEMORY_MAX_MB, max(_DEFAULT_MIN_MEMORY_MAX_MB, physical_mb // 4))


def resolve_child_memory_max_bytes(configured_mb: int | None = None) -> int | None:
    """Resolve per-scope ``MemoryMax`` in bytes, or ``None`` when disabled.

    - ``configured_mb == 0`` disables ``MemoryMax`` (keeps scope + ``choom``).
    - ``configured_mb >= 64`` uses that explicit MiB limit.
    - ``configured_mb is None`` (or invalid) uses ``default_child_memory_max_mb()``.
    - Any finite limit is clamped to the tightest enclosing cgroup ``memory.max``.
    """
    if configured_mb == 0:
        return None
    if isinstance(configured_mb, int) and not isinstance(configured_mb, bool) and configured_mb >= _MIN_MEMORY_MAX_MB:
        target_bytes = configured_mb * _MIB
    else:
        target_bytes = default_child_memory_max_mb() * _MIB
    enclosing = enclosing_cgroup_memory_max_bytes()
    if enclosing is not None and enclosing < target_bytes:
        return enclosing
    return target_bytes


def _raw_scope_argv(
    binary: str,
    unit_name: str,
    inner_argv: Sequence[str],
    *,
    memory_max_bytes: int | None = None,
    no_expand: bool | None = None,
) -> list[str]:
    use_no_expand = _SCOPE_NO_EXPAND if no_expand is None else no_expand
    no_expand_flags = ["--expand-environment=no"] if use_no_expand else []
    limit = ["--property", f"MemoryMax={memory_max_bytes}"] if memory_max_bytes is not None else []
    return [
        binary,
        "--user",
        "--scope",
        "--quiet",
        *no_expand_flags,
        "--unit",
        unit_name,
        "--collect",
        "--property",
        "MemoryAccounting=yes",
        *limit,
        "--",
        *inner_argv,
    ]


def _cached_probe_verdict() -> bool | None:
    if _SCOPE_AVAILABLE is None:
        return None
    if time.monotonic() - _SCOPE_PROBED_AT >= _SCOPE_PROBE_TTL_SECONDS:
        return None
    return _SCOPE_AVAILABLE


def probe_scope_available() -> bool:
    """TTL-cached (60s) probe for ``systemd-run --user --scope`` and ``choom -n 1000``."""
    global _SCOPE_AVAILABLE, _SCOPE_PROBED_AT, _SCOPE_NO_EXPAND, _OOM_PREFERENCE_PREFIX
    verdict = _cached_probe_verdict()
    if verdict is not None:
        return verdict
    with _SCOPE_PROBE_LOCK:
        verdict = _cached_probe_verdict()
        if verdict is not None:
            return verdict
        available = False
        if _IS_LINUX:
            try:
                binary = shutil.which("systemd-run")
                if binary:
                    probe_unit = f"{_SCOPE_PREFIX}-probe-{os.getpid()}-{uuid.uuid4().hex[:8]}.scope"
                    choom = shutil.which("choom")
                    prefix = [choom, "-n", str(_CHILD_OOM_SCORE_ADJ), "--"] if choom else []
                    probe_inner = [
                        "/bin/sh",
                        "-c",
                        '"$@"; exit 0',
                        "sh",
                        *prefix,
                        "/bin/sh",
                        "-c",
                        'read -r n </proc/self/oom_score_adj && echo "$n"',
                    ]
                    result: subprocess.CompletedProcess[bytes] | None = None
                    for _attempt in range(2):
                        result = subprocess.run(
                            _raw_scope_argv(binary, probe_unit, probe_inner),
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            timeout=3,
                            env=systemd_user_bus_env(),
                            check=False,
                        )
                        if not (
                            result.returncode
                            and _SCOPE_NO_EXPAND
                            and b"expand-environment" in (result.stderr or b"")
                        ):
                            break
                        _SCOPE_NO_EXPAND = False
                    available = result is not None and result.returncode == 0
                    raised = (
                        result is not None
                        and (result.stdout or b"").strip() == str(_CHILD_OOM_SCORE_ADJ).encode()
                    )
                    _OOM_PREFERENCE_PREFIX = prefix if (available and raised) else []
                    if available and not raised:
                        _warn_once(
                            "choom",
                            "hermes-agy could not raise child OOM score via choom -n %d; "
                            "children still run in isolated scopes",
                            _CHILD_OOM_SCORE_ADJ,
                        )
                    if not available and result is not None:
                        stderr = (result.stderr or b"").decode("utf-8", "replace").strip()
                        logger.debug(
                            "hermes-agy systemd-run --user --scope probe failed (rc=%s): %s",
                            result.returncode,
                            stderr,
                        )
            except Exception as exc:
                logger.debug("hermes-agy systemd-run --user --scope probe error: %s", exc)
        _SCOPE_AVAILABLE = available
        _SCOPE_PROBED_AT = time.monotonic()
        return available


def invalidate_probe_if_bus_lost(spawn_env: dict[str, str]) -> bool:
    """Clear a cached True verdict when the user D-Bus socket has disappeared."""
    global _SCOPE_AVAILABLE, _SCOPE_PROBED_AT
    if not _IS_LINUX:
        return False
    base_env = dict(spawn_env)
    base_env.pop("DBUS_SESSION_BUS_ADDRESS", None)
    if "DBUS_SESSION_BUS_ADDRESS" in systemd_user_bus_env(base_env):
        return False
    with _SCOPE_PROBE_LOCK:
        _SCOPE_AVAILABLE = False
        _SCOPE_PROBED_AT = time.monotonic()
    return True


def build_scope_argv(
    command: Sequence[str],
    *,
    memory_max_mb: int | None = None,
    owner_pid: int | None = None,
    token: str | None = None,
) -> tuple[list[str], str] | None:
    """Wrap *command* in a transient user systemd scope, or return ``None`` if unavailable."""
    if not _IS_LINUX:
        return None
    if not probe_scope_available():
        return None
    binary = shutil.which("systemd-run")
    if not binary:
        return None
    pid = os.getpid() if owner_pid is None else int(owner_pid)
    tok = uuid.uuid4().hex[:8] if not token else str(token)
    unit_name = f"{_SCOPE_PREFIX}-{pid}-{tok}.scope"
    memory_max_bytes = resolve_child_memory_max_bytes(memory_max_mb)
    with _SCOPE_PROBE_LOCK:
        no_expand = _SCOPE_NO_EXPAND
        oom_prefix = list(_OOM_PREFERENCE_PREFIX)
    inner = [*oom_prefix, *[str(part) for part in command]]
    argv = _raw_scope_argv(
        binary,
        unit_name,
        inner,
        memory_max_bytes=memory_max_bytes,
        no_expand=no_expand,
    )
    return argv, unit_name


def wrap_spawn_if_enabled(
    command: Sequence[str],
    env: dict[str, str],
    *,
    enabled: bool = True,
    memory_max_mb: int | None = None,
) -> tuple[list[str], dict[str, str], str | None]:
    """Return ``(argv, env, scope_unit)`` wrapped in a user scope when enabled and available."""
    cmd_list = [str(part) for part in command]
    if not enabled or not _IS_LINUX:
        return cmd_list, env, None
    built = build_scope_argv(cmd_list, memory_max_mb=memory_max_mb)
    if built is None:
        return cmd_list, env, None
    scoped_argv, unit_name = built
    return scoped_argv, systemd_user_bus_env(env), unit_name


def _normalize_scope_unit(unit_name: str) -> str:
    cleaned = unit_name.strip()
    if cleaned and not cleaned.endswith(".scope"):
        return f"{cleaned}.scope"
    return cleaned


def stop_scope_unit(unit_name: str | None, *, no_block: bool = True) -> bool:
    """Best-effort ``systemctl --user [--no-block] stop <unit_name>``."""
    if not _IS_LINUX or not isinstance(unit_name, str) or not unit_name.strip():
        return False
    binary = shutil.which("systemctl")
    if binary is None:
        return False
    normalized = _normalize_scope_unit(unit_name)
    cmd = [binary, "--user"]
    if no_block:
        cmd.append("--no-block")
    cmd.extend(["stop", normalized])
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            timeout=15,
            stdin=subprocess.DEVNULL,
            env=systemd_user_bus_env(),
            check=False,
        )
        if result.returncode != 0:
            stderr = (result.stderr or b"").decode("utf-8", "replace").strip()
            lowered = stderr.lower()
            if any(marker in lowered for marker in ("not loaded", "not found", "does not exist")):
                return True
            logger.debug(
                "systemctl --user stop %s exited %d: %s",
                normalized,
                result.returncode,
                stderr,
            )
            return False
        return True
    except Exception as exc:
        logger.debug("systemctl --user stop %s failed: %s", normalized, exc)
        return False


def list_agy_scope_units() -> list[str]:
    """Return loaded ``hermes-agy-*.scope`` unit names from the user systemd manager."""
    if not _IS_LINUX:
        return []
    binary = shutil.which("systemctl")
    if binary is None:
        return []
    try:
        result = subprocess.run(
            [
                binary,
                "--user",
                "list-units",
                "--type=scope",
                "--all",
                "--plain",
                "--no-legend",
                "--no-pager",
                f"{_SCOPE_PREFIX}-*.scope",
            ],
            capture_output=True,
            timeout=15,
            stdin=subprocess.DEVNULL,
            env=systemd_user_bus_env(),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    units: list[str] = []
    for line in (result.stdout or b"").decode("utf-8", "replace").splitlines():
        fields = line.split()
        if fields and fields[0].endswith(".scope"):
            units.append(fields[0])
    return units


def parse_agy_scope_owner_pid(unit_name: str) -> int | None:
    """Parse ``<owner_pid>`` from ``hermes-agy-<owner_pid>-<token>.scope``, else ``None``."""
    if not isinstance(unit_name, str):
        return None
    match = _AGY_SCOPE_RE.match(unit_name.strip())
    if not match:
        return None
    pid = int(match.group(1))
    return pid if pid > 0 else None


def _pid_exists(pid: int) -> bool:
    """Return True if *pid* refers to a live process (fail-safe on PermissionError)."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def sweep_dead_agy_scopes() -> int:
    """Stop every ``hermes-agy-<pid>-*.scope`` whose owner PID is no longer alive.

    Never touches scopes belonging to live PIDs or foreign unit prefixes.
    Returns the number of dead-owner scopes stopped.
    """
    if not _IS_LINUX:
        return 0
    swept = 0
    for unit in list_agy_scope_units():
        owner_pid = parse_agy_scope_owner_pid(unit)
        if owner_pid is None or _pid_exists(owner_pid):
            continue
        if stop_scope_unit(unit, no_block=True):
            swept += 1
    return swept


def sweep_dead_agy_scopes_once() -> None:
    """Run :func:`sweep_dead_agy_scopes` at most once per process (best-effort)."""
    global _ORPHAN_SWEEP_DONE
    if not _IS_LINUX or _ORPHAN_SWEEP_DONE:
        return
    with _ORPHAN_SWEEP_LOCK:
        if _ORPHAN_SWEEP_DONE:
            return
        _ORPHAN_SWEEP_DONE = True
    try:
        swept = sweep_dead_agy_scopes()
        if swept:
            logger.info("swept %d orphaned hermes-agy scope(s) from dead owner process(es)", swept)
    except Exception:
        logger.debug("sweeping dead hermes-agy scopes failed", exc_info=True)
