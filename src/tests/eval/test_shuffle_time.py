from pathlib import Path

import pytest
import torch

from povs.eval import exercises
from povs.eval.exercises import SHUFFLE_VARIANTS, shuffle_time_per_deck_size
from povs.eval.utils import resolve_memory_limit, time_cpu_op


@pytest.mark.parametrize(
    "budget, expected_calls, expected_times",
    [
        (None, 5, 3),  # No limit: all warm-ups and runs
        (100.0, 5, 3),  # Budget not reached
        (0.0, 1, 1),  # Budget exhausted by the first warm-up, which becomes the measurement
    ],
)
def test_time_budget(budget: float | None, expected_calls: int, expected_times: int) -> None:
    calls, setups = [], []
    times = time_cpu_op(
        lambda: calls.append(1), num_warmup=2, num_runs=3, time_budget_s=budget, setup=lambda: setups.append(1)
    )
    assert len(calls) == len(setups) == expected_calls
    assert len(times) == expected_times


def _run(tmp_path: Path, **kwargs):
    return shuffle_time_per_deck_size(**{
        "deck_sizes": [1000],
        "variants": list(SHUFFLE_VARIANTS),
        "iterations": 2,
        "instance_size": 128,
        "num_runs": 2,
        "num_warmup_runs": 1,
        "time_budget_s": None,
        "povs_options_per_deck_size": {},
        "default_options": None,
        "memmap_options": None,
        "memmap_dir": tmp_path,
        "host_memory_limit": None,
        "cuda_memory_limit": None,
        "dtype": torch.float16,
        "seed": 42,
        "tolerate_errors": False,
        **kwargs,
    })


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device available")
def test_shuffle_time_all_variants(tmp_path: Path) -> None:
    results = _run(tmp_path)
    assert [r.variant for r in results] == list(SHUFFLE_VARIANTS)
    assert all(len(r.times_ms) == 2 and min(r.times_ms) > 0 for r in results)
    assert {r.variant for r in results if r.options} == {"povs_cuda", "povs_memmap"}
    assert not list(tmp_path.iterdir()), "temporary memmap file was left behind"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device available")
def test_shuffle_time_insufficient_host_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset_bytes = 1000 * 128 * 2
    monkeypatch.setattr(
        exercises, "get_available_host_bytes", lambda: exercises._HOST_MEMORY_RESERVE_BYTES + int(1.5 * dataset_bytes)
    )
    kwargs = {"variants": ["numpy", "torch_cpu"], "tolerate_errors": True}

    numpy, torch_cpu = _run(tmp_path, **kwargs)
    assert numpy.error is None
    assert isinstance(torch_cpu.error, MemoryError) and torch_cpu.times_ms is None

    with pytest.raises(MemoryError):
        _run(tmp_path, variants=["torch_cpu"])


@pytest.mark.parametrize(
    "limit, expected", [(None, 1000), (1, 1000), (1.0, 1000), (0.5, 500), (800, 800), (1000, 1000)]
)
def test_resolve_memory_limit(limit: float | None, expected: int) -> None:
    assert resolve_memory_limit(limit, total_bytes=1000) == expected


@pytest.mark.parametrize("limit", [0, -1, 1001])
def test_resolve_memory_limit_invalid(limit: float) -> None:
    with pytest.raises(AssertionError):
        resolve_memory_limit(limit, total_bytes=1000)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device available")
def test_shuffle_time_memory_limits(tmp_path: Path) -> None:
    """Each variant drops out at the deck size that doesn't fit its memory limit, and only memmap never does."""
    deck_sizes = [50_000, 200_000, 1_000_000]  # 12, 49 and 244 MiB
    results = _run(
        tmp_path,
        deck_sizes=deck_sizes,
        num_runs=1,
        tolerate_errors=True,
        host_memory_limit=64 * 2**20,
        cuda_memory_limit=64 * 2**20,
    )
    succeeded = {v: [r.deck_size for r in results if r.variant == v and r.times_ms] for v in SHUFFLE_VARIANTS}
    assert succeeded == {
        "numpy": deck_sizes[:2],
        "torch_cpu": deck_sizes[:1],
        "torch_cuda": deck_sizes[:1],
        "povs_cuda": deck_sizes[:2],
        "povs_memmap": deck_sizes,
    }
    assert all(isinstance(r.error, MemoryError) for r in results if not r.times_ms)

    # Memmaps only need multiple iterations when they don't fit in a single virtual block
    assert [r.iterations for r in results if r.variant == "povs_memmap"] == [1, 2, 2]
    assert torch.cuda.get_per_process_memory_fraction(0) == 1.0
