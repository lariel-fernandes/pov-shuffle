from typing import NamedTuple


class BuildParams(NamedTuple):
    """Build-time parameters used to compile the CUDA extension."""

    debug_mode: bool
    cuda_arch: list[str]
    vblock_sizes: list[int]
    pblock_sizes: list[int]
    instance_sizes: list[int]
    cartesian_instancing: bool
    instantiations: list
    instantiations_all_types: list


class Options(NamedTuple):
    """POV Shuffle algorithm options.

    :param virtual_block_size: Virtual block size, in number of physical blocks.
    :param physical_block_size: Physical block size, in number of instances.
    :param offsets: List of valid offsets to sample at random in each shuffling iteration, in number of instances.

    Params for the torch+cuda implementation:
    :param gpu_thread_block_size: GPU thread-block size (only used in CUDA implementation).

    Params for the memmap implementation:
    :param memmap_cuda_device_id: CUDA device where virtual blocks are loaded and shuffled.
    :param memmap_batch_size: Number of virtual blocks loaded to the GPU at a time. If not specified, it's chosen from
                              the available GPU memory. The memory usage is about twice the size of a batch, so it can
                              be reduced with a smaller batch size and/or a smaller `physical_block_size`.
                              If only the batch size is specified, physical blocks are sized to fill the GPU memory.
    """

    virtual_block_size: int | None = None
    physical_block_size: int | None = None
    offsets: list[int] | None = None

    gpu_thread_block_size: int | None = None

    memmap_batch_size: int | None = None
    memmap_cuda_device_id: int | None = None
