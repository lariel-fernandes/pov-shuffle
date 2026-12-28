import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch

import povs
from povs import Options
from povs.memmap import (
    _choose_offsets,
    _choose_pblock_size,
    _get_available_gpu_bytes,
    _get_batch_permutation,
    optim_options_for_dataset,
    shuffle,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device available")

_OPTS_SMALL = Options(physical_block_size=16, virtual_block_size=2, offsets=[4, 8], memmap_cuda_device_id=0)


@dataclass
class _Case:
    deck_size: int
    instance_shape: tuple[int, ...]
    iterations: int
    options: Options | None
    id: str | None = None

    def __post_init__(self):
        if self.id is None:
            shape = "x".join(map(str, self.instance_shape))
            opts = list(self.options).__repr__().replace(" ", "") if self.options else ""
            self.id = f"deck{self.deck_size}_shape{shape}_iter{self.iterations}{'_opts' if opts else ''}{opts}"


def _make_memmap(deck_size: int, instance_shape: tuple[int, ...], path: Path) -> np.memmap:
    flat = np.arange(deck_size * math.prod(instance_shape), dtype=np.float32).reshape(deck_size, *instance_shape)
    mm = np.memmap(path, dtype=np.float32, mode="w+", shape=(deck_size, *instance_shape))
    mm[:] = flat
    mm.flush()
    return mm


def _check_integrity(data: np.memmap, deck_size: int, instance_shape: tuple[int, ...]) -> None:
    instance_size = math.prod(instance_shape)
    flat = np.asarray(data).reshape(deck_size, instance_size)
    instance_ids = flat[:, 0].astype(np.int64) // instance_size
    assert sorted(instance_ids.tolist()) == list(range(deck_size)), "deck integrity failed"
    assert instance_ids.tolist() != list(range(deck_size)), "deck was not shuffled"
    expected = (instance_ids[:, None] * instance_size + np.arange(instance_size)).astype(np.float32)
    assert np.array_equal(flat, expected), "instance integrity failed"


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, id=case.id)
        for case in [
            _Case(*vals)
            for vals in product(
                [
                    32,  # 2 full pblocks, 1 vblock — clean baseline
                    48,  # n_pblocks=3 not divisible by vblock_size=2 — padding slot only
                    40,  # deck_size % pblk != 0 — partial pblock + padding slot
                    128,  # larger deck
                ],
                [(8,), (2, 4)],
                [1, 3],
                [_OPTS_SMALL, None],
            )
        ]
    ],
)
def test_pov_shuffle_memmap(case: _Case, tmp_path: Path) -> None:
    mm = _make_memmap(case.deck_size, case.instance_shape, tmp_path / "deck.memmap")
    shuffle(mm, iterations=case.iterations, options=case.options, seed=42)
    _check_integrity(mm, case.deck_size, case.instance_shape)


def test_pov_shuffle_memmap_padding_block(tmp_path: Path) -> None:
    """Regression: every valid physical block must be shuffled when n_pblocks % vblock_size != 0.

    deck_size=48, pblock_size=16 → n_pblocks=3, not divisible by vblock_size=2.
    The last virtual block has one padding slot; the real block paired with it must still be shuffled.
    """
    n_pblocks = 3  # ceil(48 / 16)
    pblock_size = 16

    for seed in range(20):
        mm = _make_memmap(48, (8,), tmp_path / f"deck_{seed}.memmap")
        original = np.array(mm)
        shuffle(mm, iterations=1, options=_OPTS_SMALL, seed=seed)

        for pbid in range(n_pblocks):
            block = slice(pbid * pblock_size, pbid * pblock_size + pblock_size)
            assert not np.array_equal(mm[block], original[block]), (
                f"Physical block {pbid} was not shuffled with seed={seed}"
            )


def test_pov_shuffle_memmap_partial_pblock(tmp_path: Path) -> None:
    """Regression: partial last physical block must be shuffled without data corruption.

    deck_size=40, pblock_size=16 → n_pblocks=3, last pblock has only 8 valid instances.
    n_pblocks=3 is also not divisible by vblock_size=2, exercising both edge cases together.
    Only valid instances may be loaded and permuted — verified by _check_integrity.
    """
    deck_size = 40

    for seed in range(20):
        mm = _make_memmap(deck_size, (8,), tmp_path / f"deck_{seed}.memmap")
        shuffle(mm, iterations=1, options=_OPTS_SMALL, seed=seed)
        _check_integrity(mm, deck_size, (8,))


@pytest.mark.parametrize("batch_size", [1, 2, 3, 100])
@pytest.mark.parametrize("pblock_size, vblock_size", [(16, 2), (16, 4), (17, 2), (48, 2)])
def test_pov_shuffle_memmap_wrap_around(pblock_size: int, vblock_size: int, batch_size: int, tmp_path: Path) -> None:
    """Offsets that make different blocks wrap around the end, also with pblock sizes that aren't a power of 2."""
    deck_size = 131

    for offset in (1, 7, 100, 130):
        mm = _make_memmap(deck_size, (8,), tmp_path / f"deck_{offset}.memmap")
        opts = Options(vblock_size, pblock_size, offsets=[offset, offset], memmap_batch_size=batch_size)
        shuffle(mm, iterations=3, options=opts, seed=42)
        _check_integrity(mm, deck_size, (8,))


def test_pov_shuffle_memmap_persists_and_is_reproducible(tmp_path: Path) -> None:
    results = []
    for i, seed in enumerate([42, 42, 43]):
        path = tmp_path / f"deck_{i}.memmap"
        shuffle(_make_memmap(128, (8,), path), iterations=2, options=_OPTS_SMALL, seed=seed)
        results.append(np.fromfile(path, dtype=np.float32))

    assert np.array_equal(results[0], results[1])
    assert not np.array_equal(results[0], results[2])


@pytest.mark.parametrize("dtype", ["bool", "uint8", "int8", "int16", "float16", "int64", "float64"])
def test_pov_shuffle_memmap_dtypes(dtype: str, tmp_path: Path) -> None:
    mm = np.memmap(tmp_path / "deck.memmap", dtype=dtype, mode="w+", shape=(100,))
    mm[:] = np.arange(100) % 2 if dtype == "bool" else np.arange(100)
    original = np.array(mm)
    shuffle(mm, iterations=1, options=_OPTS_SMALL, seed=42)
    assert not np.array_equal(mm, original)
    assert np.array_equal(np.sort(mm), np.sort(original))


def test_pov_shuffle_memmap_read_only(tmp_path: Path) -> None:
    _make_memmap(32, (8,), tmp_path / "deck.memmap")
    mm = np.memmap(tmp_path / "deck.memmap", dtype=np.float32, mode="r", shape=(32, 8))
    with pytest.raises(AssertionError, match="read-only"):
        shuffle(mm, iterations=1, options=_OPTS_SMALL, seed=42)


def test_optim_options_small_dataset(tmp_path: Path) -> None:
    """A dataset that fits in GPU memory is covered by a single virtual block of 2 physical blocks."""
    options = optim_options_for_dataset(_make_memmap(101, (8,), tmp_path / "deck.memmap"), None)
    assert options.virtual_block_size == 2
    assert options.physical_block_size == 51


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("instance_size", [1, 8, 1024, 2**20])
def test_choose_pblock_size_fits_gpu_memory(instance_size: int, batch_size: int) -> None:
    pblock_size = _choose_pblock_size(
        deck_size=2**50, instance_size=instance_size, dtype_bytes=4, vblock_size=2, batch_size=batch_size, device_id=0
    )
    batch_bytes = batch_size * 2 * pblock_size * instance_size * 4
    available = _get_available_gpu_bytes(0)

    assert batch_bytes < 0.5 * available
    if instance_size >= 1024:  # Otherwise the permutation index takes a relevant part of the memory
        assert batch_bytes > 0.4 * available


def test_batch_permutation_keeps_vblocks_apart() -> None:
    sizes = [32, 7, 1, 40]
    generator = torch.Generator(device="cuda:0").manual_seed(42)
    first, second = (_get_batch_permutation(sizes, generator).cpu() for _ in range(2))

    assert not torch.equal(first, second)
    start = 0
    for size, vblock in zip(sizes, first.split(sizes)):
        assert sorted(vblock.tolist()) == list(range(start, start + size))
        assert size == 1 or vblock.tolist() != list(range(start, start + size))
        start += size


def test_optim_options_batch_size(tmp_path: Path) -> None:
    mm = _make_memmap(1024, (8,), tmp_path / "deck.memmap")

    # Small blocks: load as many virtual blocks as there are, since they all fit in memory
    assert optim_options_for_dataset(mm, Options(physical_block_size=16)).memmap_batch_size == 32
    # The specified batch size is respected
    assert optim_options_for_dataset(mm, Options(physical_block_size=16, memmap_batch_size=3)).memmap_batch_size == 3
    # Default blocks: one virtual block at a time
    assert optim_options_for_dataset(mm, None).memmap_batch_size == 1


@pytest.mark.parametrize(
    "deck_size, pblock_size", [(2, 16), (10, 16), (1000, 16), (1000, 17), (1000, 500), (10**9, 642_604)]
)
def test_choose_offsets_spread(deck_size: int, pblock_size: int) -> None:
    offsets = _choose_offsets(deck_size, pblock_size)
    limit = min(deck_size, pblock_size)

    assert offsets[0] == 0
    assert len(set(offsets)) == len(offsets) == min(16, limit)
    assert limit - math.ceil(limit / len(offsets)) <= offsets[-1] < limit


def test_public_api_routes_memmap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*_, **__):
        raise AssertionError("memmap was routed to the numpy implementation")

    monkeypatch.setattr(povs.povs_numpy, "shuffle", _fail)
    monkeypatch.setattr(povs.povs_numpy, "optim_options_for_dataset", _fail)

    mm = _make_memmap(128, (8,), tmp_path / "deck.memmap")
    assert povs.optim_options_for_dataset(mm).memmap_batch_size == 1
    povs.shuffle(mm, iterations=1, seed=42)
    _check_integrity(mm, 128, (8,))


def test_memmap_without_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(AssertionError, match="requires a CUDA device"):
        povs.shuffle(_make_memmap(32, (8,), tmp_path / "deck.memmap"))


@pytest.mark.parametrize("cap_mib", [64, 128, 200])
@pytest.mark.parametrize("instance_size", [1, 128])
def test_pov_shuffle_memmap_respects_gpu_memory_cap(cap_mib: int, instance_size: int, tmp_path: Path) -> None:
    """Default options must fit the memory cap set for the process, for a dataset larger than it."""
    cap = cap_mib * 2**20
    mm = np.memmap(
        tmp_path / "deck.memmap",
        dtype=np.int32,
        mode="w+",
        shape=(int(1.3 * cap) // (4 * instance_size), instance_size),
    )
    mm[:] = np.arange(len(mm))[:, None]

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory)
    try:
        shuffle(mm, iterations=2, options=None, seed=42)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)

    assert torch.cuda.max_memory_reserved() <= cap
    assert np.array_equal(np.sort(mm[:, 0]), np.arange(len(mm)))
    assert (mm == mm[:, :1]).all()
