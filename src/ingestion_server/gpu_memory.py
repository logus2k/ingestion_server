"""GPU memory given back when idle.

PyTorch keeps the memory a conversion needed reserved after it ends, so the next one is fast: docling's layout and
table models and the OCR retry leave it at their peak. Measured 2026-10-15 on Cortex's machine: this service held
3,452 MiB of the card after a day of ingestion, nearly all of it free blocks kept for later. After `idle_seconds` with
no conversion, those free blocks are handed back to the card (`torch.cuda.empty_cache()`); the models stay loaded, so
the next document pays only a little allocation.

The release takes the conversion lock without waiting (pdf_docling._CONVERT_LOCK): never during a conversion.

    GET  /v1/admin/gpu-memory   {release_when_idle, idle_seconds, reserved_mib, allocated_mib, released_mib}
    PUT  /v1/admin/gpu-memory   {release_when_idle?, idle_seconds?}   (bearer token, as the other write routes)
    POST /v1/admin/gpu-memory/release   the free blocks given back now {ok, freed_mib, ...} (bearer token; Cortex's GPU
                                        ledger before a Movies render; ok=false during a conversion)
Defaults from the environment: GPU_RELEASE_IDLE (true), GPU_RELEASE_IDLE_SECONDS (120). Cortex sets them from its
settings (Settings > Transcription, "GPU memory").
"""
from __future__ import annotations

import gc
import logging
import os
import threading
import time

logger = logging.getLogger("ingestion.gpu_memory")

_state = {
    "release_when_idle": os.environ.get("GPU_RELEASE_IDLE", "true").strip().lower() not in ("0", "false", "no", "off"),
    "idle_seconds": max(10, int(os.environ.get("GPU_RELEASE_IDLE_SECONDS", "120"))),
}
_last_use = [time.monotonic()]
_released = [True]          # nothing used since the last release (or since start): nothing to give back
_total_released_mib = [0.0]
_lock: list = [None]        # the conversion lock, set by start()


def _torch():
    try:
        import torch
        return torch if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001 - no torch, no GPU: nothing to release
        return None


def used() -> None:
    """A conversion just ended: the clock starts again."""
    _last_use[0] = time.monotonic()
    _released[0] = False


def snapshot() -> dict:
    t = _torch()
    reserved = t.cuda.memory_reserved() / 2**20 if t else 0.0
    allocated = t.cuda.memory_allocated() / 2**20 if t else 0.0
    return {**_state, "reserved_mib": round(reserved), "allocated_mib": round(allocated),
            "released_mib": round(_total_released_mib[0]), "idle_for_seconds": round(time.monotonic() - _last_use[0])}


def configure(release_when_idle: bool | None = None, idle_seconds: int | None = None) -> dict:
    if release_when_idle is not None:
        _state["release_when_idle"] = bool(release_when_idle)
    if idle_seconds is not None:
        _state["idle_seconds"] = max(10, int(idle_seconds))
    logger.info("gpu memory: release when idle %s, after %d s", _state["release_when_idle"], _state["idle_seconds"])
    return snapshot()


def release(asked: bool = False, unload: bool = False) -> float | None:
    """Hand the free blocks back; None when a conversion holds the lock (tried again later). MiB given back. `asked`:
    by POST /v1/admin/gpu-memory/release (Cortex's GPU ledger), not by the idle clock. `unload`: docling's models too
    (pdf_docling.unload: the converters dropped, rebuilt by the next conversion as after a start) - asked by Cortex's
    ledger before a Movies render: kept loaded, they held ~1.3 GB of the card after any conversion and renders were
    refused for want of 1 GB (Cortex register #468, 2026-11-16)."""
    t = _torch()
    lock = _lock[0]
    if lock is not None and not lock.acquire(blocking=False):
        return None
    try:
        from .chunking import pdf_docling
        if t is None:
            # no GPU: docling's models live in the process's own memory - 2.3 GB after one structural parse on a CPU-only
            # laptop, kept for ever (Cortex register #759, 2026-12-01: this returned 0 without a card). The idle release
            # drops them (the next conversion rebuilds them, as after a start) and gives the freed pages back to the
            # system - the allocator keeps them otherwise (malloc_trim, as embeddings-server learnt: Cortex #732)
            before = _rss_mib()
            pdf_docling.unload()
            gc.collect()
            _malloc_trim()
            freed = before - _rss_mib()
            unload = True
            still = _rss_mib()
        else:
            before = t.cuda.memory_reserved()
            if unload:
                pdf_docling.unload()
            gc.collect()
            t.cuda.empty_cache()
            freed = (before - t.cuda.memory_reserved()) / 2**20
            still = t.cuda.memory_reserved() / 2**20
    finally:
        if lock is not None:
            lock.release()
    _released[0] = True
    _total_released_mib[0] += max(0.0, freed)
    logger.info("gpu memory: %s%s, %.0f MiB given back to %s (%.0f MiB still %s)",
                "asked" if asked else f"idle {time.monotonic() - _last_use[0]:.0f} s", ", models unloaded" if unload else "",
                freed, "the card" if t is not None else "the system", still, "reserved" if t is not None else "resident")
    return freed


def _rss_mib() -> float:
    """The process's resident memory, MiB (Linux)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


def _malloc_trim() -> None:
    """glibc's free pages back to the system; nothing elsewhere."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001 - not glibc: the pages stay with the allocator
        pass


def _loop() -> None:
    while True:
        time.sleep(15)
        try:
            if (_state["release_when_idle"] and not _released[0]
                    and time.monotonic() - _last_use[0] >= _state["idle_seconds"]):
                release()
        except Exception:  # noqa: BLE001 - the watcher never dies
            logger.exception("gpu memory: release failed")


def start(conversion_lock) -> None:
    _lock[0] = conversion_lock
    threading.Thread(target=_loop, name="gpu-memory", daemon=True).start()
