import gc
import json
import logging
import mmap
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from tqdm import tqdm

from povs import optim_options_for_dataset, shuffle
from povs.common import get_block_counts
from povs.constants import RANDPERM_INDEX_BYTES, RANDPERM_PEAK_BYTES
from povs.types import Options

from .lstm import LSTMSettings, lstm_predictability
from .metrics import get_ngram_tvd, get_ngram_tvd_event_space, get_pos_tvd_event_space, get_sample_deficit, get_tvd
from .types import NgramSpec
from .utils import (
    get_available_host_bytes,
    get_total_host_bytes,
    resolve_memory_limit,
    time_cpu_op,
    time_cuda_op,
)

_logger = logging.getLogger(__name__)

# RAM to always leave free for other processes
_HOST_MEMORY_RESERVE_BYTES = 2**30


class ShuffleTiming(NamedTuple):
    deck_size: int
    variant: str
    times_ms: list[float] | None  # one per timed run, None if error
    iterations: int | None = None  # POV Shuffle iterations, None for baselines
    options: Options | None = None  # options after inference for dataset, None for baselines
    error: Exception | None = None


def shuffle_time_per_deck_size(
    deck_sizes: list[int],
    variants: list[str],
    iterations: int,
    instance_size: int,
    num_runs: int,
    num_warmup_runs: int,
    time_budget_s: float | None,
    povs_options_per_deck_size: dict[int, Options | None],
    default_options: Options | None,
    memmap_options: Options | None,
    memmap_dir: Path,
    host_memory_limit: float | None,
    cuda_memory_limit: float | None,
    dtype: torch.dtype,
    seed: int,
    tolerate_errors: bool,
    cuda_device_id: int = 0,
) -> list[ShuffleTiming]:
    """Measure the time of different shuffle implementations across deck sizes.

    :param deck_sizes: Deck sizes to benchmark.
    :param variants: Implementations to benchmark, as keys of `SHUFFLE_VARIANTS`.
    :param iterations: Number of POV Shuffle iterations per timed call. When a memmap fits in a single virtual block,
        only 1 iteration is done, as that is already a uniform shuffle.
    :param instance_size: Feature dimension; each dataset has shape (deck_size, instance_size).
    :param num_runs: Number of timed runs per deck size and variant.
    :param num_warmup_runs: Number of warm-up calls before measurement.
    :param time_budget_s: Time after which a variant isn't repeated any more for the same deck size (see `_time_op`).
    :param povs_options_per_deck_size: POV Shuffle options to use for each deck size, for tensors on CUDA.
    :param default_options: Default POV Shuffle options for deck sizes without specific options, for tensors on CUDA.
    :param memmap_options: POV Shuffle options for memmaps.
    :param memmap_dir: Directory for temporary memmap files. Must be on a disk, not on RAM (e.g. tmpfs).
    :param host_memory_limit: Simulated RAM capacity, as a ratio of the actual one if up to 1, otherwise in bytes.
        Variants that would need more than that are not run, with a `MemoryError` being recorded. The same happens if
        they fit the limit but not the RAM that is currently free, as trying it could get other processes killed.
        It doesn't restrict the page cache, so memmaps larger than the limit may still be partially cached in RAM.
    :param cuda_memory_limit: Same as `host_memory_limit`, for GPU memory. It's also enforced on PyTorch allocations,
        and POV Shuffle sizes the batches of a memmap according to it.
    :param dtype: Numeric data type.
    :param seed: Random seed.
    :param tolerate_errors: If False, re-raise the first error immediately; if True, record it and continue.
    :param cuda_device_id: Integer ID of the CUDA device on which to allocate and time operations.
    """
    host_limit_bytes = resolve_memory_limit(host_memory_limit, get_total_host_bytes())
    cuda_total_bytes = torch.cuda.get_device_properties(cuda_device_id).total_memory
    cuda_limit_bytes = resolve_memory_limit(cuda_memory_limit, cuda_total_bytes)

    previous_cuda_cap = torch.cuda.get_per_process_memory_fraction(cuda_device_id)
    torch.cuda.set_per_process_memory_fraction(cuda_limit_bytes / cuda_total_bytes, cuda_device_id)
    try:
        return [
            _time_shuffle(
                variant,
                _ShuffleCase(
                    shape=(deck_size, instance_size),
                    dtype=dtype,
                    iterations=iterations,
                    seed=seed,
                    device=torch.device("cuda", cuda_device_id),
                    cuda_options=povs_options_per_deck_size.get(deck_size) or default_options,
                    memmap_options=memmap_options,
                    memmap_dir=memmap_dir,
                    host_limit_bytes=host_limit_bytes,
                    cuda_limit_bytes=cuda_limit_bytes,
                ),
                num_runs=num_runs,
                num_warmup_runs=num_warmup_runs,
                time_budget_s=time_budget_s,
                tolerate_errors=tolerate_errors,
            )
            for deck_size in tqdm(deck_sizes, desc="Deck sizes")
            for variant in tqdm(variants, desc=f"Variants (deck size {deck_size})", leave=False)
        ]
    finally:
        torch.cuda.set_per_process_memory_fraction(previous_cuda_cap, cuda_device_id)


def _time_shuffle(
    variant: str,
    case: "_ShuffleCase",
    num_runs: int,
    num_warmup_runs: int,
    time_budget_s: float | None,
    tolerate_errors: bool,
) -> ShuffleTiming:
    times_ms: list[float] | None = None
    iterations: int | None = None
    options: Options | None = None
    error: Exception | None = None

    try:
        with SHUFFLE_VARIANTS[variant](case) as prepared:
            options = prepared.options
            iterations = prepared.iterations
            times_ms = prepared.timer(
                prepared.op,
                num_warmup=num_warmup_runs,
                num_runs=num_runs,
                time_budget_s=time_budget_s,
                setup=prepared.setup,
            )
    except Exception as e:
        if not tolerate_errors:
            raise
        # Drop the traceback, as its frames would keep the dataset allocated
        error = e.with_traceback(None)
        error.__context__ = None

    prepared = None  # Release the dataset before measuring the next variant
    gc.collect()
    torch.cuda.empty_cache()

    _logger.info("deck=%d %s: %s", case.shape[0], variant, times_ms or repr(error))
    return ShuffleTiming(case.shape[0], variant, times_ms, iterations, options, error)


class _ShuffleCase(NamedTuple):
    shape: tuple[int, int]
    dtype: torch.dtype
    iterations: int
    seed: int
    device: torch.device
    cuda_options: Options | None
    memmap_options: Options | None
    memmap_dir: Path
    host_limit_bytes: int
    cuda_limit_bytes: int

    @property
    def num_bytes(self) -> int:
        return self.shape[0] * self.shape[1] * self.dtype.itemsize


class _PreparedShuffle(NamedTuple):
    op: Callable[[], None]
    timer: Callable[..., list[float]]
    options: Options | None = None
    iterations: int | None = None
    setup: Callable[[], None] | None = None


@contextmanager
def _prepare_numpy(case: _ShuffleCase) -> Iterator[_PreparedShuffle]:
    """Fisher-Yates in place on CPU."""
    _require_host_memory(case, case.num_bytes)
    data = torch.ones(case.shape, dtype=case.dtype).numpy()
    rng = np.random.default_rng(case.seed)
    yield _PreparedShuffle(op=lambda: rng.shuffle(data), timer=time_cpu_op)


@contextmanager
def _prepare_torch_cpu(case: _ShuffleCase) -> Iterator[_PreparedShuffle]:
    """Random permutation index on CPU. Takes twice the memory of the dataset, plus the index."""
    _require_host_memory(case, 2 * case.num_bytes + case.shape[0] * RANDPERM_INDEX_BYTES)
    yield _PreparedShuffle(op=_get_randperm_op(case, torch.device("cpu")), timer=time_cpu_op)


@contextmanager
def _prepare_torch_cuda(case: _ShuffleCase) -> Iterator[_PreparedShuffle]:
    """Random permutation index on CUDA. Takes twice the memory of the dataset, plus the index."""
    index_bytes = case.shape[0] * RANDPERM_INDEX_BYTES
    peak_index_bytes = case.shape[0] * RANDPERM_PEAK_BYTES
    _require_cuda_memory(case, case.num_bytes + max(peak_index_bytes, index_bytes + case.num_bytes))
    yield _PreparedShuffle(op=_get_randperm_op(case, case.device), timer=time_cuda_op)


@contextmanager
def _prepare_povs_cuda(case: _ShuffleCase) -> Iterator[_PreparedShuffle]:
    """POV Shuffle in place on CUDA."""
    _require_cuda_memory(case, case.num_bytes)
    data = torch.ones(case.shape, dtype=case.dtype, device=case.device)
    options = optim_options_for_dataset(data, case.cuda_options)
    yield _PreparedShuffle(
        op=lambda: shuffle(data, iterations=case.iterations, options=options, seed=case.seed),
        timer=time_cuda_op,
        options=options,
        iterations=case.iterations,
    )


@contextmanager
def _prepare_povs_memmap(case: _ShuffleCase) -> Iterator[_PreparedShuffle]:
    """POV Shuffle in place on a file, with batches being processed on CUDA."""
    case.memmap_dir.mkdir(parents=True, exist_ok=True)
    if (free := shutil.disk_usage(case.memmap_dir).free) < case.num_bytes:
        raise OSError(f"Memmap needs {case.num_bytes} bytes, but only {free} are free on disk")

    with tempfile.TemporaryDirectory(dir=case.memmap_dir) as tmp_dir:
        path = Path(tmp_dir) / "deck.memmap"
        data = np.memmap(path, dtype=str(case.dtype).split(".")[-1], mode="w+", shape=case.shape)
        for start in range(0, len(data), chunk_size := max(1, 2**28 * len(data) // case.num_bytes)):
            data[start : start + chunk_size] = 1  # Actually write the file, so it's not sparse
        data.flush()

        options = optim_options_for_dataset(
            data, (case.memmap_options or Options())._replace(memmap_cuda_device_id=case.device.index)
        )
        # A single virtual block covering the whole deck is already shuffled uniformly by 1 iteration
        _, n_vblocks = get_block_counts(**options._asdict(), deck_size=len(data))
        iterations = 1 if n_vblocks == 1 else case.iterations
        yield _PreparedShuffle(
            op=lambda: shuffle(data, iterations=iterations, options=options, seed=case.seed),
            timer=time_cpu_op,
            options=options,
            iterations=iterations,
            setup=lambda: _evict_from_page_cache(data, path),  # Start each run by reading from the disk
        )


SHUFFLE_VARIANTS = {
    "numpy": _prepare_numpy,
    "torch_cpu": _prepare_torch_cpu,
    "torch_cuda": _prepare_torch_cuda,
    "povs_cuda": _prepare_povs_cuda,
    "povs_memmap": _prepare_povs_memmap,
}


def _get_randperm_op(case: _ShuffleCase, device: torch.device) -> Callable[[], None]:
    data = torch.ones(case.shape, dtype=case.dtype, device=device)
    generator = torch.Generator(device=device).manual_seed(case.seed)

    def _op() -> None:
        data[:] = data[torch.randperm(len(data), device=device, generator=generator)]

    return _op


def _require_cuda_memory(case: _ShuffleCase, needed_bytes: int) -> None:
    if needed_bytes > case.cuda_limit_bytes:
        raise MemoryError(
            f"Not attempted: needs {needed_bytes / 2**30:.2f} GiB of GPU memory, "
            f"over the limit of {case.cuda_limit_bytes / 2**30:.2f} GiB"
        )


def _require_host_memory(case: _ShuffleCase, needed_bytes: int) -> None:
    if needed_bytes > case.host_limit_bytes:
        raise MemoryError(
            f"Not attempted: needs {needed_bytes / 2**30:.2f} GiB of RAM, "
            f"over the limit of {case.host_limit_bytes / 2**30:.2f} GiB"
        )
    available = get_available_host_bytes() - _HOST_MEMORY_RESERVE_BYTES
    if needed_bytes > available:
        raise MemoryError(
            f"Not attempted: needs {needed_bytes / 2**30:.2f} GiB of RAM, which is within the limit, but only {available / 2**30:.2f} GiB are free"
        )


def _evict_from_page_cache(data: np.memmap, path: Path) -> None:
    """Make the next access to a memmap read from the disk."""
    data.flush()
    data._mmap.madvise(mmap.MADV_DONTNEED)  # Unmap the pages, as the kernel doesn't evict mapped ones
    with path.open("rb") as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


class _BreakingPointPerDeckSizeResult(NamedTuple):
    options: Options  # metric_name -> deficit
    sample_deficit: dict[str, int]
    positional_breaking_point: int | None = None
    ngram_breaking_points: dict[NgramSpec, int | None] = {}  # (n, skip) -> iteration | None
    lstm_breaking_point: int | None = None
    non_convergences: list[str] | None = None  # metric names that did not converge within max iterations


class BreakingPointPerDeckSizeResult(NamedTuple):
    deck_sizes: dict[int, _BreakingPointPerDeckSizeResult]  # deck_size -> _BreakingPointPerDeckSizeResult


def breaking_point_per_deck_size(
    deck_sizes: list,
    num_episodes: int,
    ngram_specs: list[NgramSpec],
    positional_tolerance: float,
    ngram_tolerances: dict,
    default_ngram_tolerance: float,
    max_iterations_per_deck_size: dict,
    default_max_iterations: int,
    povs_options_per_deck_size: dict,
    default_options,
    rng: np.random.Generator,
    dtype,
    device: str,
    lstm_settings: LSTMSettings | None = None,
    lstm_tolerance: float = 0.01,
    checkpoint_dir: Path | None = None,
) -> BreakingPointPerDeckSizeResult:
    """Find the breaking point iteration per deck size for all bias metrics.

    For each deck size, runs POV shuffle iteratively until every bias metric's TVD is within tolerance
    of the corresponding baseline TVD, or the iteration cap is reached.

    :param deck_sizes: Deck sizes to test.
    :param num_episodes: Number of independent shuffles sampled to estimate the output distribution.
    :param ngram_specs: N-gram degrees to measure TVD, optionally with skip values to define skip-grams.
    :param positional_tolerance: Convergence threshold for positional TVD.
    :param ngram_tolerances: Per-degree convergence thresholds, keyed by n-gram degree.
    :param default_ngram_tolerance: Fallback threshold for degrees absent from ``ngram_tolerances``.
    :param max_iterations_per_deck_size: Hard iteration cap per deck size.
    :param default_max_iterations: Fallback cap for deck sizes without a specific entry.
    :param povs_options_per_deck_size: POV Shuffle options per deck size; ``None`` uses ``default_options``.
    :param default_options: Default POV Shuffle options.
    :param rng: Random number generator for reproducibility.
    :param dtype: Torch dtype for the deck tensor (e.g. ``torch.int32``).
    :param device: Torch device on which the deck tensor lives and is shuffled.
    :param lstm_settings: If provided, trains an LSTM at each iteration and tracks its convergence to
        the baseline predictability using ``lstm_tolerance`` as the threshold.
    :param lstm_tolerance: Convergence threshold for LSTM predictability.
    :param checkpoint_dir: If provided, episodes and metrics are persisted under
        ``<checkpoint_dir>/<deck_size>/baseline/`` and ``<checkpoint_dir>/<deck_size>/pov_<k>/``.
        Existing checkpoints are loaded instead of recomputed, enabling crash recovery.
    """
    final_result = BreakingPointPerDeckSizeResult(deck_sizes={})

    for deck_size in tqdm(deck_sizes, desc="Deck sizes"):
        deck = torch.arange(deck_size, dtype=dtype, device=device)
        cur_options = optim_options_for_dataset(deck, povs_options_per_deck_size.get(deck_size) or default_options)

        final_result.deck_sizes[deck_size] = result = _BreakingPointPerDeckSizeResult(
            options=cur_options,
            sample_deficit={
                "positional": get_sample_deficit(num_episodes, deck_size, get_pos_tvd_event_space(deck_size)),
                **{
                    spec.title: get_sample_deficit(
                        num_episodes, deck_size, get_ngram_tvd_event_space(deck_size, spec.n)
                    )
                    for spec in ngram_specs
                },
            },
        )

        max_iter = max_iterations_per_deck_size.get(deck_size, default_max_iterations)
        ds_ckpt = checkpoint_dir / str(deck_size) if checkpoint_dir is not None else None
        _logger.info("deck=%d: starting (max_iterations=%d)", deck_size, max_iter)

        # --- Baseline ---
        if baseline_eps := _ckpt_load_episodes(ds_ckpt, "baseline"):
            _logger.info("deck=%d baseline: loaded episodes from checkpoint", deck_size)
        else:
            _logger.info("deck=%d baseline: generating %d episodes", deck_size, num_episodes)
            baseline_eps = deck.unsqueeze(0).expand(num_episodes, -1).clone().cpu().numpy()
            for i in tqdm(range(num_episodes), desc="Baseline episodes", leave=False):
                rng.shuffle(baseline_eps[i])
            _ckpt_save_episodes(ds_ckpt, "baseline", baseline_eps)

        baseline_metrics = _ckpt_load_metrics(ds_ckpt, "baseline") or {}

        if "positional" not in baseline_metrics:
            _logger.info("deck=%d baseline: computing positional TVD", deck_size)
            baseline_metrics["positional"] = get_tvd(baseline_eps)
            _ckpt_save_metrics(ds_ckpt, "baseline", baseline_metrics)
        else:
            _logger.info("deck=%d baseline: positional TVD loaded from checkpoint", deck_size)

        for spec in ngram_specs:
            if spec.title not in baseline_metrics:
                _logger.info("deck=%d baseline: computing %s TVD", deck_size, spec.title)
                baseline_metrics[spec.title] = get_ngram_tvd(baseline_eps, spec.n, skip=spec.skip)
                _ckpt_save_metrics(ds_ckpt, "baseline", baseline_metrics)
            else:
                _logger.info("deck=%d baseline: %s TVD loaded from checkpoint", deck_size, spec.title)

        if lstm_settings is not None and "lstm_predictability" not in baseline_metrics:
            _logger.info("deck=%d baseline: computing LSTM predictability", deck_size)
            baseline_metrics["lstm_predictability"] = lstm_predictability(
                baseline_eps, deck_size, lstm_settings, device
            )
            _ckpt_save_metrics(ds_ckpt, "baseline", baseline_metrics)
        elif lstm_settings is not None:
            _logger.info("deck=%d baseline: LSTM predictability loaded from checkpoint", deck_size)

        baseline_pos = baseline_metrics["positional"]
        baseline_ngram = {spec: baseline_metrics[spec.title] for spec in ngram_specs}
        baseline_lstm_val = baseline_metrics.get("lstm_predictability")

        # --- Iterations ---
        pos_bp: int | None = None
        ngram_bp: dict = {spec: None for spec in ngram_specs}
        lstm_bp: int | None = None

        episodes: np.ndarray = np.array([])
        for iteration in tqdm(range(1, max_iter + 1), desc="Iterations", leave=False):
            ckpt_name = f"pov_{iteration}"

            if loaded_episodes := _ckpt_load_episodes(ds_ckpt, ckpt_name):
                _logger.info("deck=%d iter=%d: loaded episodes from checkpoint", deck_size, iteration)
                episodes = loaded_episodes
            else:
                if iteration == 1:
                    _logger.info("deck=%d iter=%d: initializing episodes", deck_size, iteration)
                    episodes = deck.unsqueeze(0).expand(num_episodes, -1).clone().cpu().numpy()
                assert len(episodes), "Episodes are not initialized after the first iteration. This should never happen"

                episodes_t = torch.as_tensor(episodes, dtype=dtype, device=device)
                for s in range(num_episodes):
                    shuffle(episodes_t[s], iterations=1, seed=rng, options=cur_options)
                _ckpt_save_episodes(ds_ckpt, ckpt_name, episodes := episodes_t.cpu().numpy())  # noqa

            iter_metrics = _ckpt_load_metrics(ds_ckpt, ckpt_name) or {}

            if pos_bp is None:
                if (pos_tvd := iter_metrics.get("positional")) is not None:
                    _logger.info("deck=%d iter=%d: positional TVD loaded from checkpoint", deck_size, iteration)
                else:
                    _logger.info("deck=%d iter=%d: computing positional TVD", deck_size, iteration)
                    iter_metrics["positional"] = pos_tvd = get_tvd(episodes)
                    _ckpt_save_metrics(ds_ckpt, ckpt_name, iter_metrics)

                if pos_tvd - baseline_pos < positional_tolerance:
                    pos_bp = iteration
                    _logger.info("deck=%d iter=%d: positional breaking point", deck_size, iteration)

            for spec in ngram_specs:
                if ngram_bp[spec] is None:
                    if (ngram_tvd := iter_metrics.get(spec.title)) is not None:
                        _logger.info("deck=%d iter=%d: %s TVD loaded from checkpoint", deck_size, iteration, spec.title)
                    else:
                        _logger.info("deck=%d iter=%d: computing %s TVD", deck_size, iteration, spec.title)
                        iter_metrics[spec.title] = ngram_tvd = get_ngram_tvd(episodes, spec.n, skip=spec.skip)
                        _ckpt_save_metrics(ds_ckpt, ckpt_name, iter_metrics)

                    if ngram_tvd - baseline_ngram[spec] < ngram_tolerances.get(spec.n, default_ngram_tolerance):
                        ngram_bp[spec] = iteration
                        _logger.info("deck=%d iter=%d: %s breaking point", deck_size, iteration, spec.title)

            if lstm_settings is not None and lstm_bp is None:
                if (lstm_pred := iter_metrics.get("lstm_predictability")) is not None:
                    _logger.info("deck=%d iter=%d: LSTM predictability loaded from checkpoint", deck_size, iteration)
                else:
                    _logger.info("deck=%d iter=%d: computing LSTM predictability", deck_size, iteration)
                    iter_metrics["lstm_predictability"] = lstm_pred = lstm_predictability(
                        episodes, deck_size, lstm_settings, device
                    )
                    _ckpt_save_metrics(ds_ckpt, ckpt_name, iter_metrics)

                if lstm_pred - baseline_lstm_val < lstm_tolerance:
                    lstm_bp = iteration
                    _logger.info("deck=%d iter=%d: LSTM breaking point", deck_size, iteration)

            tvd_converged = pos_bp is not None and all(ngram_bp.values())
            lstm_converged = lstm_settings is None or lstm_bp is not None
            if tvd_converged and lstm_converged:
                break
        else:
            result.non_convergences = [
                *(["positional"] if pos_bp is None else []),
                *[spec.title for spec, bp in ngram_bp.items() if bp is None],
                *(["lstm_predictability"] if lstm_settings is not None and lstm_bp is None else []),
            ]

        result.positional_breaking_point = pos_bp
        result.ngram_breaking_points = ngram_bp
        if lstm_settings is not None:
            result.lstm_breaking_point = lstm_bp

    return final_result


def _ckpt_load_episodes(ds_ckpt: Path | None, name: str) -> np.ndarray | None:
    if ds_ckpt is None:
        return None
    npy = ds_ckpt / name / "episodes.npy"
    return np.load(npy) if npy.exists() else None


def _ckpt_save_episodes(ds_ckpt: Path | None, name: str, episodes: np.ndarray) -> None:
    if ds_ckpt is None:
        return
    (d := ds_ckpt / name).mkdir(parents=True, exist_ok=True)
    np.save(d / "episodes.npy", episodes)


def _ckpt_load_metrics(ds_ckpt: Path | None, name: str) -> dict | None:
    if ds_ckpt is None:
        return None
    path = ds_ckpt / name / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


def _ckpt_save_metrics(ds_ckpt: Path | None, name: str, metrics: dict) -> None:
    if ds_ckpt is None:
        return
    (d := ds_ckpt / name).mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(metrics))


class BiasPerIterResult(NamedTuple):
    options: Options  # options after inference for dataset
    sample_deficits: dict[str, int]  # metric_name -> int

    baseline_pos_tvd: float
    pos_tvds: np.ndarray  # shape (max_iterations,)

    baseline_ngram_tvds: np.ndarray  # shape (len(ngrams_specs),)
    ngram_tvds: np.ndarray  # shape (max_iterations, len(ngrams_specs))

    baseline_lstm_predictability: float | None = None
    lstm_predictabilities: np.ndarray | None = None  # shape (max_iterations,)


def bias_per_iteration(
    deck_size: int,
    num_samples: int,
    max_iterations: int,
    options: Options | None,
    rng: np.random.Generator,
    ngram_specs: list[NgramSpec],
    dtype: torch.dtype,
    device: str,
    lstm_settings: LSTMSettings | None = None,
) -> BiasPerIterResult:
    """Measure the Total Variation Distance of the deck shuffling as a function of the number of shuffle iterations.

    :param deck_size: The generated deck is a monotonically increasing sequence from 0 to `deck_size-1`
    :param num_samples: The number of deck permutations to perform, for estimating the resulting distribution.
    :param max_iterations: Test between 1 and max iterations (inclusive).
    :param options: POV Shuffle algorithm options.
    :param rng: Random number generator for reproducibility.
    :param ngram_specs: N-gram degrees to measure TVD, optionally with skip values to define skip-grams.
    :param dtype: Torch dtype for the deck tensor.
    :param device: Torch device on which to allocate and shuffle the deck tensor.
    :param lstm_settings: If provided, trains an LSTM to measure RTD predictability using the
        context window size from ``settings.context_length``.
    """
    deck = torch.arange(deck_size, dtype=dtype, device=device)
    options = optim_options_for_dataset(deck, options)

    tvds = np.zeros(max_iterations, dtype=float)
    ngram_tvds = np.zeros((max_iterations, len(ngram_specs)), dtype=float)
    lstm_pred = np.zeros(max_iterations) if lstm_settings is not None else None

    # Initialize samples and determine the TVD of the POV Shuffle after each iteration
    samples = deck.unsqueeze(0).expand(num_samples, -1).clone()
    for i in tqdm(range(max_iterations), desc="Iterations"):
        for sample_id in tqdm(range(num_samples), desc="Samples", leave=False):
            shuffle(samples[sample_id], iterations=1, seed=rng, options=options)
        samples_np = samples.cpu().numpy()
        tvds[i] = get_tvd(samples_np)
        ngram_tvds[i, :] = np.array([get_ngram_tvd(samples_np, n, skip=skip) for n, skip in ngram_specs])
        if lstm_settings is not None and lstm_pred is not None:
            lstm_pred[i] = lstm_predictability(samples_np, deck_size, lstm_settings, device)

    # Re-initialize samples and determine the TVD of a perfect shuffle (baseline)
    samples_np = deck.unsqueeze(0).expand(num_samples, -1).clone().cpu().numpy()
    for sample_id in tqdm(range(num_samples), desc="Samples (baseline)"):
        rng.shuffle(samples_np[sample_id])
    baseline_tvd = get_tvd(samples_np)
    baseline_ngram_tvds = np.array([get_ngram_tvd(samples_np, n, skip=skip) for n, skip in ngram_specs])
    baseline_lstm = (
        lstm_predictability(samples_np, deck_size, lstm_settings, device) if lstm_settings is not None else None
    )

    sample_deficits = {
        "positional": get_sample_deficit(num_samples, deck_size, get_pos_tvd_event_space(deck_size)),
        **{
            spec.title: get_sample_deficit(num_samples, deck_size, get_ngram_tvd_event_space(deck_size, spec.n))
            for spec in ngram_specs
        },
    }

    return BiasPerIterResult(
        pos_tvds=tvds,
        baseline_pos_tvd=baseline_tvd,
        ngram_tvds=ngram_tvds,
        baseline_ngram_tvds=baseline_ngram_tvds,
        options=options,
        sample_deficits=sample_deficits,
        lstm_predictabilities=lstm_pred,
        baseline_lstm_predictability=baseline_lstm,
    )
