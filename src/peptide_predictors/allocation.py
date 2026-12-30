"""Budget simultaneously active library workers rather than individual model calls."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import parallelism
from .registry import MODELS

if TYPE_CHECKING:
    from .config import PredictionConfig

POINTS = 4
GIB = 1 << 30
# Allow a model runtime and its inference buffers per active process.
WORKER_BYTES = 3 * GIB
WEIGHTS = {"rt": 4, "im": 6, "ms2": 12}


def memory_limit() -> int:
    """Find the memory ceiling, including nested Linux control groups."""
    limit = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    for path in parallelism.cgroup_folders(
        Path("/sys/fs/cgroup"), Path("/proc/self/cgroup"), "memory"
    ):
        for name in ("memory.max", "memory.limit_in_bytes"):
            item = path / name
            if item.is_file() and (value := item.read_text().strip()).isdigit():
                limit = min(limit, int(value))
    return limit


def _divide(widths: dict[str, int], available: int, fitted: bool) -> dict[str, int]:
    """Allocate from capped quotas with fixed minima and stable largest remainders."""
    minimum = dict.fromkeys(widths, 1)
    if fitted:
        minimum["ms2"] = min(POINTS, widths["ms2"])
    if sum(minimum.values()) >= available:
        return minimum
    result: dict[str, int] = {}
    pending = list(widths)
    while pending:
        total = sum(WEIGHTS[k] for k in pending)
        quota = {k: available * WEIGHTS[k] / total for k in pending}
        capped = [k for k in pending if quota[k] >= widths[k]]
        small = [k for k in pending if quota[k] < minimum[k]]
        if not capped and not small:
            result.update({k: int(quota[k]) for k in pending})
            extra = available - sum(result[k] for k in pending)
            for k in sorted(pending, key=lambda t: quota[t] % 1, reverse=True)[:extra]:
                result[k] += 1
            break
        # Saturate upper bounds before assigning the remaining minima.
        for key in capped or small:
            result[key] = widths[key] if capped else minimum[key]
            available -= result[key]
            pending.remove(key)
    return result


def resources(cfg: PredictionConfig, rows: int = 0) -> dict[str, Any]:
    """Resolve thread counts, memory admission, batch sizes and CE concurrency once."""
    models = cfg.predictors.enabled()
    caps = parallelism.thread_counts(models, cfg.runtime.threads)
    budget = parallelism.library_budget()
    sizes = {
        task: cfg.runtime.batch_size or MODELS[name]["library_batch_size"][task]
        for task, name in models.items()
    }
    fitted = (
        cfg.collision_energy.mode == "spline"
        and "library_sampling" in MODELS[models["ms2"]]
        and len(cfg.collision_energy.energies) == POINTS
    )
    minimum = len(models) - 1 + (min(POINTS, caps["ms2"]) if fitted else 1)
    producer = 2 if budget >= minimum + 2 else 1
    counts = _divide(caps, budget - producer, fitted)
    workers = []
    if fitted:
        share, extra = divmod(counts["ms2"], POINTS)
        workers = [max(1, share + (i < extra)) for i in range(POINTS)]
    memory = memory_limit()
    # Target table, expanded pairs, sort/join scratch and one bounded layout buffer.
    reserve = GIB + rows * (512 + 384 * len(cfg.library.prepare_for))
    slots = max(1, (memory - reserve) // WORKER_BYTES)
    others = len(models) - 1
    measured = MODELS[models["ms2"]].get("threads_per_process", {})
    width = measured.get(parallelism.profile(), counts["ms2"])
    processes = 1 if fitted else max(1, min(counts["ms2"] // width, slots - others))
    return {
        "threads": counts,
        "batch_sizes": sizes,
        "ce_threads": workers,
        "schedule": {
            "cores": budget,
            "layout": producer,
            "memory_bytes": memory,
            "reserve_bytes": reserve,
            "worker_bytes": WORKER_BYTES,
            "slots": min(slots, budget, others + (POINTS if fitted else processes)),
            "ms2_processes": processes,
        },
    }
