# Closed-open interval for sampling a numerical seed from a distribution.
# Aligned with the respective constants in `povs.cu` for reproducibility.
MIN_SEED = 1
MAX_SEED = 1000

# Minimum number of valid offsets so that the random offset sampling
# at each shuffle iteration doesn't yield always the same fixed offset.
MIN_OFFSETS = 2

# In the case of smallest instance size (1) and smallest dtype bytes (16) this pblock size allows
# `povs.optim._choose_offsets` to produce at least `MIN_OFFSETS` valid offsets (namely the offset list [0, 8])
MIN_PBLOCK_SIZE = 16

# In the case of smallest pblock size (16), these vblock sizes preserve the requirements:
# - Being larger than 1
# - Being a power of 2
# - Not exceeding pblock size
# - Being a divisor of pblock size
MIN_VBLOCK_SIZE = 2

# Offset bits must be a multiple of at least this number in order to allow vectorized copy to SM shared memory
MIN_MEM_ALIGNMENT_BITS = 16

# Maximum copy vectorization to SM shared memory occurs when offset bits is a multiple of this number
MAX_MEM_ALIGNMENT_BITS = 128

# Fraction of the available GPU memory that the memmap implementation plans to use at its peak.
# The remainder is a safety margin for allocator overhead and for other processes using the GPU.
MEMMAP_GPU_MEM_FRACTION = 0.9

# Minimum size of that safety margin, as PyTorch reserves GPU memory in segments of up to 20 MiB for small allocations
MEMMAP_MIN_GPU_MEM_MARGIN_BYTES = 32 * 2**20

# Batches larger than this are not chosen automatically, as they bring no speedup and also take as much RAM.
# It doesn't limit the size of a single virtual block, which is loaded directly from the memmap to the GPU.
MEMMAP_MAX_AUTO_BATCH_BYTES = 2**28

# GPU memory taken by `torch.randperm`, in bytes per permuted item
RANDPERM_INDEX_BYTES = 8  # Resulting int64 index
RANDPERM_PEAK_BYTES = 49  # Peak while generating it, including the result (measured with torch 2.12)

MIN_CUDA_ARCH = (7, 5)
MAX_BLOCK_SIZE = 1024
MIN_BLOCk_SIZE = 32  # 1 warp

# Lookup of Cuda Compute capability (major, minor) tuple to a tuple of:
# - Thread-Block size for ideal occupancy (disregarding memory constraints, which are handled separately)
# - Number of thread-blocks per SM when using that thread-block size (again, if not constrained by memory)
CUDA_CC_IDEAL_OCCUPANCY: dict[tuple[int, int], tuple[int, int]] = {
    (12, 0): (64, 24),
    (11, 0): (64, 24),
    (10, 3): (64, 32),
    (10, 0): (64, 32),
    (9, 0): (64, 32),
    (8, 9): (64, 24),
    (8, 7): (96, 16),
    (8, 6): (96, 16),
    (8, 0): (64, 16),
    (7, 5): (64, 16),
}
CUDA_DEFAULT_IDEAL_OCCUPANCY = (64, 24)
