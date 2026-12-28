import math
import typing
import warnings

import numpy as np
import torch

from .common import (
    get_block_counts,
    get_dtype_bytes,
    get_instance_size,
    povs_preflight,
    purge_dependent_param,
)
from .constants import (
    MEMMAP_GPU_MEM_FRACTION,
    MEMMAP_MAX_AUTO_BATCH_BYTES,
    MEMMAP_MIN_GPU_MEM_MARGIN_BYTES,
    MIN_PBLOCK_SIZE,
    MIN_VBLOCK_SIZE,
    RANDPERM_INDEX_BYTES,
    RANDPERM_PEAK_BYTES,
)
from .types import Options
from .utils import numpy_to_torch_dtype


def shuffle(
    data: np.memmap,
    iterations: int,
    options: Options | None,
    seed: int,
) -> None:
    """POV Shuffle implementation for `numpy.memmap`, with PyTorch on GPU memory.

    Virtual blocks are processed in batches: each batch is loaded from the memmap to the GPU, where every
    virtual block is shuffled with a random permutation, then written back to its physical blocks in the memmap.

    :param data: Memmap file wrapper to shuffle in place along the axis 0.
    :param iterations: Number of shuffling iterations to perform.
    :param options: POV Shuffle algorithm options.
    :param seed: Random seed.
    """
    _check_cuda()

    options = typing.cast(
        "_MemmapOptions",
        options if options_is_complete(options) else optim_options_for_dataset(data, options),
    )

    preflight(data, iterations, options)

    device = torch.device("cuda", options.memmap_cuda_device_id)
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    n_pblocks, n_vblocks = get_block_counts(**options._asdict(), deck_size=len(data))

    vbid_2_bids = np.arange(n_vblocks * options.virtual_block_size).reshape((n_vblocks, options.virtual_block_size))
    vbid_2_bids[vbid_2_bids >= n_pblocks] = -1

    # GPU buffer for a batch of virtual blocks, reused across all of them
    batch_size = min(options.memmap_batch_size, n_vblocks)
    buffer_size = min(batch_size * options.virtual_block_size * options.physical_block_size, len(data))
    buffer = torch.empty((buffer_size, *data.shape[1:]), device=device, dtype=numpy_to_torch_dtype(data.dtype))

    # With many blocks per batch, gather them on RAM to do a single GPU transfer instead of a small one per block
    staging = torch.empty(buffer.shape, dtype=buffer.dtype) if batch_size > 1 else None

    for _ in range(iterations):
        rng.shuffle(vbid_2_bids.ravel())
        offset = options.offsets[rng.integers(0, len(options.offsets))]  # Sample a pblocks start offset

        for i in range(0, n_vblocks, batch_size):
            _shuffle_batch(
                data, vbid_2_bids[i : i + batch_size], offset, options.physical_block_size, buffer, staging, generator
            )

        data.flush()


class _MemmapOptions(Options):
    virtual_block_size: int
    physical_block_size: int
    offsets: list[int]
    memmap_batch_size: int
    memmap_cuda_device_id: int


def options_is_complete(options: Options | None) -> bool:
    return options is not None and None not in (
        options.virtual_block_size,
        options.physical_block_size,
        options.offsets,
        options.memmap_batch_size,
        options.memmap_cuda_device_id,
    )


def optim_options_for_dataset(
    data: np.memmap,
    options: Options | None,
) -> Options:
    """Choose POV Shuffle options for dataset."""
    _check_cuda()
    options = options or Options()

    if options_is_complete(options):
        warnings.warn("All parameters already specified, skipping optimization")
        return options

    if options.physical_block_size is None and options.offsets is not None:
        options = purge_dependent_param(options, "physical_block_size", "offsets")

    instance_size = get_instance_size(data)
    dtype_bytes = get_dtype_bytes(data)

    return Options(
        memmap_cuda_device_id=(device_id := options.memmap_cuda_device_id or 0),
        virtual_block_size=(vblk := options.virtual_block_size or MIN_VBLOCK_SIZE),
        physical_block_size=(
            pblk := options.physical_block_size
            or _choose_pblock_size(
                deck_size=data.shape[0],
                instance_size=instance_size,
                dtype_bytes=dtype_bytes,
                vblock_size=vblk,
                batch_size=options.memmap_batch_size or 1,
                device_id=device_id,
            )
        ),
        memmap_batch_size=options.memmap_batch_size
        or _choose_batch_size(
            deck_size=data.shape[0],
            instance_size=instance_size,
            dtype_bytes=dtype_bytes,
            vblock_size=vblk,
            pblock_size=pblk,
            device_id=device_id,
        ),
        offsets=options.offsets or _choose_offsets(deck_size=data.shape[0], pblock_size=pblk),
    )


def preflight(
    data: np.memmap,
    iterations: int,
    options: _MemmapOptions,
) -> None:
    """Preflight checks for POV Shuffle on memmaps."""
    dtypes = (np.bool_, np.uint8, np.int8, np.int16, np.int32, np.int64, np.float16, np.float32, np.float64)
    assert data.dtype in dtypes, f"Invalid dtype {data.dtype}, must be one of {dtypes}"
    assert data.flags.writeable, "memmap must be writeable, but was opened in read-only mode"
    assert options.memmap_batch_size >= 1, f"memmap batch size ({options.memmap_batch_size}) must be at least 1"
    povs_preflight(data, iterations, options, for_cuda_kernel=False)


def _check_cuda() -> None:
    assert torch.cuda.is_available(), (
        "Shuffling a memmap requires a CUDA device. To shuffle it on CPU, pass `np.asarray(data)` instead"
    )


def _shuffle_batch(
    data: np.memmap,
    vblocks: np.ndarray,
    offset: int,
    pblock_size: int,
    buffer: torch.Tensor,
    staging: torch.Tensor | None,
    generator: torch.Generator,
) -> None:
    """Shuffle a batch of virtual blocks on GPU memory, given the IDs of the physical blocks in each of them."""

    # Views on the memmap, so copies happen directly from/to the file mapping
    chunks = []
    vblock_sizes = []
    for bids in vblocks:
        vblock_chunks = [
            torch.from_numpy(np.asarray(data[chunk]))
            for bid in bids
            if bid != -1
            for chunk in _get_pblock_slices(len(data), offset, int(bid) * pblock_size, pblock_size)
        ]
        chunks.extend(vblock_chunks)
        vblock_sizes.append(sum(map(len, vblock_chunks)))

    batch = buffer[: sum(vblock_sizes)]
    host = batch if staging is None else staging[: len(batch)]
    host_chunks = host.split([len(chunk) for chunk in chunks])

    for chunk, host_chunk in zip(chunks, host_chunks):
        host_chunk.copy_(chunk)
    if staging is not None:
        batch.copy_(host)

    # Indexing creates a permuted copy before the assignment, so memory usage peaks at 2x the batch
    batch[:] = batch[_get_batch_permutation(vblock_sizes, generator)]

    if staging is not None:
        host.copy_(batch)
    for chunk, host_chunk in zip(chunks, host_chunks):
        chunk.copy_(host_chunk)


def _get_batch_permutation(vblock_sizes: list[int], generator: torch.Generator) -> torch.Tensor:
    """Get a permutation of a batch that shuffles each of its contiguous virtual blocks independently."""
    device = generator.device
    perm = torch.randperm(sum(vblock_sizes), device=device, generator=generator)
    if len(vblock_sizes) == 1:
        return perm

    # Regroup the permuted instances by virtual block, preserving their random order within each one
    vbids = torch.arange(len(vblock_sizes), device=device, dtype=torch.int32)
    vbids = vbids.repeat_interleave(torch.tensor(vblock_sizes, device=device), output_size=len(perm))[perm]
    return perm[torch.argsort(vbids, stable=True)]


def _get_pblock_slices(deck_size: int, offset: int, start: int, length: int) -> list[slice]:
    """Get the slices covering a physical block of an offset array: one, or two if it wraps around the end."""
    length = min(length, deck_size - start)  # The last physical block may be partial
    start = (start + offset) % deck_size
    end = start + length

    if end <= deck_size:
        return [slice(start, end)]
    return [slice(start, deck_size), slice(0, end - deck_size)]


def _choose_pblock_size(
    deck_size: int,
    instance_size: int,
    dtype_bytes: int,
    vblock_size: int,
    batch_size: int,
    device_id: int,
) -> int:
    """Choose the physical block size so that a batch of virtual blocks takes almost half of the available GPU memory.

    The other half accommodates the permuted copy. For small instances the permutation itself is
    what dominates the memory usage, in which case the batch takes less than half.
    """
    max_instances = _get_max_instances_on_gpu(instance_size * dtype_bytes, device_id)
    pblock_size = max_instances // (vblock_size * batch_size)
    assert pblock_size >= MIN_PBLOCK_SIZE, (
        f"Cannot fit {batch_size} virtual blocks of {vblock_size} physical blocks "
        f"of at least {MIN_PBLOCK_SIZE} instances in GPU memory ({max_instances=})"
    )

    # If the whole dataset fits in one virtual block, don't make it larger than needed
    return max(MIN_PBLOCK_SIZE, min(pblock_size, math.ceil(deck_size / vblock_size)))


def _choose_batch_size(
    deck_size: int,
    instance_size: int,
    dtype_bytes: int,
    vblock_size: int,
    pblock_size: int,
    device_id: int,
) -> int:
    """Choose how many virtual blocks to load at a time, as many as useful within the available GPU memory."""
    _, n_vblocks = get_block_counts(deck_size, pblock_size, vblock_size)
    instance_bytes = instance_size * dtype_bytes
    max_instances = min(
        _get_max_instances_on_gpu(instance_bytes, device_id),
        MEMMAP_MAX_AUTO_BATCH_BYTES // instance_bytes,
    )
    return max(1, min(n_vblocks, max_instances // (vblock_size * pblock_size)))


def _choose_offsets(deck_size: int, pblock_size: int, max_offsets: int = 16) -> list[int]:
    """Choose offsets evenly spread across the physical block, so that block boundaries move substantially.

    Unlike in the CUDA kernel, there are no memory alignment constraints here.
    """
    limit = min(deck_size, pblock_size)
    n_offsets = min(max_offsets, limit)
    return [i * limit // n_offsets for i in range(n_offsets)]


def _get_max_instances_on_gpu(instance_bytes: int, device_id: int) -> int:
    """Get how many instances can be loaded and permuted at a time within the available GPU memory."""
    peak_bytes_per_instance = instance_bytes + max(
        RANDPERM_PEAK_BYTES,  # While generating the permutation
        RANDPERM_INDEX_BYTES + instance_bytes,  # While applying the permutation
    )
    available_bytes = _get_available_gpu_bytes(device_id)
    usable_bytes = min(
        int(available_bytes * MEMMAP_GPU_MEM_FRACTION),
        available_bytes - MEMMAP_MIN_GPU_MEM_MARGIN_BYTES,
    )
    return max(0, usable_bytes) // peak_bytes_per_instance


def _get_available_gpu_bytes(device_id: int) -> int:
    """GPU memory that PyTorch can still allocate.

    Includes what it holds in cache but isn't using, and respects `torch.cuda.set_per_process_memory_fraction`.
    """
    free_bytes, total_bytes = torch.cuda.mem_get_info(device_id)
    allocated_bytes = torch.cuda.memory_allocated(device_id)
    cap_bytes = int(total_bytes * torch.cuda.get_per_process_memory_fraction(device_id))
    return min(free_bytes + torch.cuda.memory_reserved(device_id), cap_bytes) - allocated_bytes
