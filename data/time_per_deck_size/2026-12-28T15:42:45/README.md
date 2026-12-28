Shuffle time per deck size experiment report.

    **Results & Metrics**:

    - `plot`: Matplotlib figure showing shuffle time vs deck size for each variant, on logarithmic scales.
              Variants have no data points for the deck sizes where they failed (e.g. out of memory).

    - `timings`: DataFrame with one row per deck size and variant. Columns:
      - `deck_size`: Number of elements in the deck.
      - `dataset_gib`: Size of the dataset in GiB.
      - `variant`: Shuffle implementation:
        - `numpy`: Fisher-Yates in place on CPU (``numpy.random.Generator.shuffle``).
        - `torch_cpu` / `torch_cuda`: Indexing with ``torch.randperm``; needs twice the memory of the dataset.
        - `povs_cuda`: POV Shuffle in place on CUDA (``povs.torch.shuffle``).
        - `povs_memmap`: POV Shuffle on a file, with batches processed on CUDA (``povs.memmap.shuffle``); includes reading and writing the disk,
          with the file being evicted from the RAM cache before each run.
      - `iterations`: Number of POV Shuffle iterations; empty for the other variants.
      - `mean_ms`: Mean time in milliseconds across timing runs; empty if failed.
      - `std_ms`: Standard deviation of the time.
      - `num_runs`: Number of timing runs. It's lower for slow cases, due to the time budget.
      - `error`: Error message, if failed.

    - `memmap_options_per_deck_size`: Resolved POV Shuffle options for memmaps, keyed by deck size.
    - `errors`: Exceptions raised, keyed by variant and deck size.
    - `cuda_device_name`: Name of the GPU used (e.g. ``"NVIDIA A100 80GB PCIe"``).
    - `cuda_compute_capability`: Compute capability of the GPU as a float (e.g. ``8.9``).
    - `cuda_memory_gib`: Total GPU memory.
    - `host_memory_gib`: Total RAM.
    - `cuda_memory_limit_gib` / `host_memory_limit_gib`: Simulated capacities; same as the total if not limited.
    