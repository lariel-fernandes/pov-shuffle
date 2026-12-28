import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any, Type

import yaml as _yaml


def time_cuda_op(
    op: Callable,
    num_warmup: int,
    num_runs: int,
    time_budget_s: float | None = None,
    setup: Callable | None = None,
) -> list[float]:
    """Time a CUDA operation using CUDA events. Returns per-run elapsed times in milliseconds.

    :param op: Callable to time; must submit work to the default CUDA stream.
    :param num_warmup: Number of warm-up calls before measurement (not timed).
    :param num_runs: Number of timed calls.
    :param time_budget_s: See `_time_op`.
    :param setup: See `_time_op`.
    """
    import torch

    def _run() -> float:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        op()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end)

    return _time_op(_run, num_warmup, num_runs, time_budget_s, setup)


def time_cpu_op(
    op: Callable,
    num_warmup: int,
    num_runs: int,
    time_budget_s: float | None = None,
    setup: Callable | None = None,
) -> list[float]:
    """Time a CPU operation using perf_counter. Returns per-run elapsed times in milliseconds.

    :param op: Callable to time. If it uses CUDA, it must only return after that work is finished.
    :param num_warmup: Number of warm-up calls before measurement (not timed).
    :param num_runs: Number of timed calls.
    :param time_budget_s: See `_time_op`.
    :param setup: See `_time_op`.
    """

    def _run() -> float:
        t0 = time.perf_counter()
        op()
        return (time.perf_counter() - t0) * 1000

    return _time_op(_run, num_warmup, num_runs, time_budget_s, setup)


def _time_op(
    run: Callable[[], float],
    num_warmup: int,
    num_runs: int,
    time_budget_s: float | None,
    setup: Callable | None,
) -> list[float]:
    """Repeat a self-timed run, including warm-ups.

    :param time_budget_s: Stop repeating once this much time has passed, including warm-ups and setups.
                          At least one time is always returned: if the warm-up alone exhausts the budget,
                          it becomes the only measurement, so slow operations run just once.
    :param setup: Called before each run (not timed).
    """
    start = time.perf_counter()
    times_ms: list[float] = []

    for i in range(num_warmup + num_runs):
        if setup is not None:
            setup()
        elapsed = run()
        out_of_budget = time_budget_s is not None and time.perf_counter() - start >= time_budget_s
        if i >= num_warmup or out_of_budget:
            times_ms.append(elapsed)
        if out_of_budget:
            break

    return times_ms


def get_available_host_bytes() -> int:
    """RAM that can be allocated without swapping, including reclaimable page cache."""
    return _read_meminfo("MemAvailable")


def get_total_host_bytes() -> int:
    return _read_meminfo("MemTotal")


def resolve_memory_limit(limit: float | None, total_bytes: int) -> int:
    """Resolve a memory limit to bytes.

    :param limit: Ratio of the total memory if up to 1, otherwise an absolute number of bytes. `None` for no limit.
    :param total_bytes: Total memory of the device, which the limit must not exceed.
    """
    if limit is None:
        return total_bytes
    assert limit > 0, f"memory limit ({limit}) must be positive"
    assert limit <= max(1, total_bytes), f"memory limit ({limit}) must not exceed the device memory ({total_bytes})"
    return int(limit * total_bytes) if limit <= 1 else int(limit)


def _read_meminfo(key: str) -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(f"{key}:"):
            return int(line.split()[1]) * 1024
    raise KeyError(key)


class _Dumper(_yaml.Dumper):
    """Patch of `yaml.Dumper`.

    Additional features:
       - Serializes NamedTuple as dict
    """

    def represent_data(self, data):
        if isinstance(data, tuple) and callable(f := getattr(data, "_asdict", None)):
            data = f()

        if isinstance(data, Exception):
            data = "".join(traceback.format_exception(type(data), data, data.__traceback__))

        return super().represent_data(data)


class yaml:
    """Namespace for extensions of the `yaml` package."""

    @staticmethod
    def dump(
        data: Any,
        *,
        sort_keys: bool = False,
        width: float = float("inf"),
        Dumper: Type[_yaml.Dumper] = _Dumper,
        **kwargs,
    ) -> str:
        """Drop-in replacement of yaml.dump with more convenient defaults."""
        return str(
            _yaml.dump(
                data,
                width=width,
                sort_keys=sort_keys,
                Dumper=Dumper,
                **kwargs,
            ),
        )
