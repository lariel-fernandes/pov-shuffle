# POV-Shuffle
_**P**arallel **O**ffset **V**irtual-block Shuffle_

A fully parallel algorithm for efficiently shuffling large datasets without copy,
while sufficiently approximating a uniform shuffle within few iterations.

## Usage

```python
import povs

# A numpy array, numpy memmap or PyTorch tensor on CPU or CUDA device
dataset = ...

# Shuffle the dataset in place
povs.shuffle(
    dataset,  # A numpy array, numpy memmap or PyTorch tensor on CPU or CUDA device
    iterations=3,
    options=povs.Options(virtual_block_size=2),  # Optional: specify full or partial algorithm options.
                                                 # Unspecified parameters are chosen automatically.
)
```
- For more details see `help(povs.shuffle)` and `help(povs.optim_options_for_dataset)`.

## Installation
```bash
uv add pov-shuffle
```

### Matching the PyTorch Version
The CUDA extension must be built against the same PyTorch version it runs with. Since UV builds packages in an isolated
environment, it may pick a newer version there than the one in your project, causing errors such as `X must be a CUDA tensor`.
To prevent that, add this to your project:
```toml
# pyproject.toml
[tool.uv.extra-build-dependencies]
pov-shuffle = [{ requirement = "torch", match-runtime = true }]
```

### Build Customization
Because of optimizations within the CUDA extension, the possible combinations of certain parameters need to be known at build-time.

See [setup.py](setup.py) for the list of environment variables that can be set at build-time in order to add support for different parameter sets.

In order to set environment variables consistently across builds we recommend using UV's [`extra-build-variables`](https://docs.astral.sh/uv/reference/settings/#extra-build-variables).
Example:
```toml
# pyproject.toml
[tool.uv.extra-build-variables.pov-shuffle]
POVS_CUDA_INSTANTIATIONS = "4,32,64,float;2,64,16,int"  # Add support for 4x32x64xFloat and 2x64x16xInt (VBlockSize x PBlockSize x InstanceSize x DType)
POVS_CUDA_INSTANCE_SIZES = "32,96,128"  # Add support for these instance sizes, in cartesian combination with supported dtypes and supported values of other parameters.
```
- Build parameters can be queried at runtime via `povs.get_build_params()`

## Performance

### Shuffle Time

Shuffle time per deck size on instances of shape `(128 x float16)`, using an NVIDIA GeForce RTX 2060 (6 GB)
and RAM artificially limited to 8 GiB. Each variant is measured up to the largest deck size that fits its storage type.

<a href="./data/time_per_deck_size/2026-12-28T15:42:45"><img src="./data/time_per_deck_size/2026-12-28T15:42:45/plot.png" alt="Shuffle time per deck size" width="640"></a>

| Label                        | Processing | Storage | Peak Storage / Dataset Size |
|------------------------------|------------|---------|-----------------------------|
| `povs.torch.shuffle (CUDA)`  | CUDA       | VRAM    | 1x                          |
| `povs.memmap.shuffle (CUDA)` | CUDA       | Disk    | 1x                          |
| `np.shuffle (CPU)`           | CPU        | RAM     | 1x                          |
| `torch.randperm (CPU)`       | CPU        | RAM     | 2x                          |
| `torch.randperm (CUDA)`      | CUDA       | VRAM    | 2x                          |

> [!NOTE]
> - `povs.torch.shuffle` runs 4 iterations (chosen based on [bias convergence](#bias-convergence)). `povs.memmap.shuffle` runs 1 iteration up to 10M instances, where the
>   dataset fits in a single virtual block (already a uniform shuffle), and 4 iterations from 20M onwards.
> - `povs.memmap.shuffle` has 1x storage rate in disk, but also uses VRAM for the batch being processed (2x the batch size), regardless of the dataset size.
> - The RAM limit is artificial and doesn't restrict the OS cache for the memmap file. With only 8 GiB of actual RAM,
>   `povs.memmap.shuffle` would take longer at the largest deck size.

### Bias Convergence

[Positional TVD bias](./docs/GLOSSARY.md#positional-tvd), [N-gram TVD biases](./docs/GLOSSARY.md#n-gram-tvd)
and [LSTM predictability bias](./docs/GLOSSARY.md#lstm-predictability)
measured for the baseline `numpy.shuffle` and for increasing iterations of the POV-shuffle,
on a dataset of 1k distinct instances and estimating the event distributions from the observation
of 3k independent shuffling episodes.

[![alt text](./data/bias_per_iter/2026-06-22T19:18:55/plot.png)](./data/bias_per_iter/2026-06-22T19:18:55)

### Breaking Point

Minimum number of POV-shuffle iterations required for each bias metric to converge to the observed value
of the respective metric for the baseline `numpy.shuffle`, as a function of the deck size.

[![alt text](./data/breaking_point_per_deck_size/2026-06-22T14:05:38/report/plot.png)](./data/breaking_point_per_deck_size/2026-06-22T14:05:38/report)

## Algorithm

### How it works
1. Partition the array into physical blocks of a specified size.
2. For each iteration:
   - Pick a random offset, so every block start is shifted from its original position, with the rightmost blocks wrapping around the array.
   - Randomly assign each few physical blocks to a virtual block, so every virtual block is contiguous by parts.
   - Each worker thread shuffles its assigned virtual block in place, using a standard shuffle algorithm (e.g. Fisher-Yates).

Because there is no overlap between virtual blocks, the algorithm can be fully parallelized without facing race conditions,
and doesn't require a temporary copy of the whole dataset to perform the shuffle in place.

Compared to a traditional local-block shuffle, the virtual block assignment significantly reduces positional bias,
while the random offset prevents the occurrence of shuffle artifacts from the physical block boundaries.

When applied to higher rank tensors, the shuffle happens along the axis 0,
with each indexable multidimensional object along that axis being treated as a flat 1D instance
(e.g. for a tensor with shape `(I, M, N)`, we shuffle the `I` instances,
each instance being a `(M, N)` matrix treated as an array of length `M*N`).

### Trade-offs

- **Block Size**:
  - Larger blocks (both physical and virtual) increase the portion of the data that needs to be loaded into each worker at each iteration.
  - On the other hand, smaller physical blocks increase the total number of physical blocks, so the host program has to do more non-parallel shuffles when randomly assigning them to virtual blocks.
  - Therefore, as a rule of thumb one should use larger blocks to shorten the time per iteration, or smaller blocks if the priority is reducing the data transfer to workers.
  - Remarkably, so far we have observed little impact of this parameter on the amount of iterations needed for shuffle convergence.

### Diagrams
Algorithm flowchart:
```mermaid
flowchart TD
  A([Array]) --> B["Partition into physical blocks\n(size = physical_block_size)"]
  B --> iter

  subgraph iter ["For each iteration"]
      direction TB                                                                                                                                                                                                         
      C[/"Pick a random offset\n(not a multiple of block size)"/]                                                                                          
      --> D["Randomly assign physical blocks\nto virtual blocks\n(virtual_block_size blocks each)"]
      --> par

      subgraph par ["In parallel — one worker per virtual block"]
          direction LR
          E["Read assigned physical blocks\nat +offset  (wrapping around array)"]
          --> F["Shuffle in local memory"]
          --> G["Write back to\noriginal positions"]
      end
  end
                                                                                                                                                           
  iter --> H([Done])
```

Sequence diagram with 2 workers shuffling 4 physical blocks (2 virtual blocks) in parallel:
```mermaid
sequenceDiagram
  participant A as Array
  participant W0 as Worker 0                                                                                                                                
  participant W1 as Worker 1

  Note over A,W1: Pick offset · Randomly assign virtual blocks

  par VB0
      W0->>A: Read blocks B1, B3 at +offset
      A-->>W0: local copy
      W0->>W0: shuffle
      W0->>A: Write back to B1, B3
  and VB1
      W1->>A: Read blocks B0, B2 at +offset
      A-->>W1: local copy
      W1->>W1: shuffle
      W1->>A: Write back to B0, B2
  end

  Note over A,W1: Non-overlapping virtual blocks — no race conditions
```
