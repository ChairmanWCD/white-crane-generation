"""Shared subprocess helpers: process-group termination and stale temp cleanup."""

import logging
import os
import shutil
import signal
import subprocess
import tempfile
import time

logger = logging.getLogger("white_crane.proc")


def terminate_process_group(proc, grace_seconds=10):
    """Terminate a subprocess and all children in its process group."""
    try:
        pgid = os.getpgid(proc.pid)
    except (ProcessLookupError, PermissionError, OSError):
        pgid = None
    if pgid is not None:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        proc.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass
    if pgid is not None:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        logger.warning("Process %s did not exit after SIGKILL", proc.pid)


def cleanup_stale_tmpdirs(prefixes, max_age_seconds):
    """Remove old leaked stage temp dirs (e.g. from killed H3 runs)."""
    base = tempfile.gettempdir()
    cutoff = time.time() - max_age_seconds
    removed = 0
    try:
        entries = os.listdir(base)
    except OSError:
        return 0
    for entry in entries:
        if not any(entry.startswith(prefix) for prefix in prefixes):
            continue
        path = os.path.join(base, entry)
        try:
            if not os.path.isdir(path) or os.path.getmtime(path) >= cutoff:
                continue
            shutil.rmtree(path, ignore_errors=True)
            if not os.path.exists(path):
                removed += 1
        except OSError:
            continue
    if removed:
        logger.info("Cleaned up %d stale temp dir(s)", removed)
    return removed
