import argparse
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..exercises import shuffle_time_per_deck_size
from ..io import save_time_per_deck_size_report
from ..params import TimePerDeckSizeParams
from ..plots import plot_time_per_deck_size
from ..reports import TimePerDeckSizeReport
from ..utils import get_total_host_bytes, resolve_memory_limit

# Parameters
_full_params = TimePerDeckSizeParams(
    seed=42,
    # With 128 x float16 instances (256 bytes), on 6 GB of GPU memory and RAM limited to 8 GiB
    deck_sizes=[
        10_000,
        100_000,
        1_000_000,
        5_000_000,  # 1.2 GiB
        10_000_000,  # 2.4 GiB
        20_000_000,  # 4.8 GiB: fits in GPU memory, but not twice as needed by torch.randperm
        40_000_000,  # 9.5 GiB: doesn't fit in the RAM limit
    ],
    variants=["numpy", "torch_cpu", "torch_cuda", "povs_cuda", "povs_memmap"],
    iterations=4,
    instance_size=128,
    num_runs=5,
    num_warmup_runs=1,
    time_budget_s=60,
    povs_options_per_deck_size={},
    default_options=None,
    memmap_options=None,
    memmap_dir="./data/.memmap",
    host_memory_limit=8 * 2**30,
    cuda_memory_limit=None,
    dtype=str(torch.float16).split(".")[-1],
    tolerate_errors=True,
    cuda_device_id=0,
)
_profiles = {
    "full": _full_params,
    # Quick validation of the benchmark itself
    "quick": _full_params._replace(
        deck_sizes=[1_000, 10_000, 100_000, 300_000, 1_500_000],
        num_runs=3,
        time_budget_s=5,
        host_memory_limit=300 * 2**20,
        cuda_memory_limit=128 * 2**20,
    ),
}

parser = argparse.ArgumentParser(description="Benchmark shuffle implementations across deck sizes")
parser.add_argument("--profile", choices=_profiles, default="full", help="Set of parameters to use")
profile = parser.parse_args().profile
params = _profiles[profile]

# Run experiment
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
start_time = datetime.now()
results = shuffle_time_per_deck_size(
    deck_sizes=params.deck_sizes,
    variants=params.variants,
    iterations=params.iterations,
    instance_size=params.instance_size,
    num_runs=params.num_runs,
    num_warmup_runs=params.num_warmup_runs,
    time_budget_s=params.time_budget_s,
    povs_options_per_deck_size=params.povs_options_per_deck_size,
    default_options=params.default_options,
    memmap_options=params.memmap_options,
    memmap_dir=Path(params.memmap_dir),
    host_memory_limit=params.host_memory_limit,
    cuda_memory_limit=params.cuda_memory_limit,
    dtype=getattr(torch, params.dtype),
    seed=params.seed,
    tolerate_errors=params.tolerate_errors,
    cuda_device_id=params.cuda_device_id,
)

# Compute stats (None where the run failed)
instance_bytes = params.instance_size * getattr(torch, params.dtype).itemsize
timings = pd.DataFrame([
    {
        "deck_size": r.deck_size,
        "dataset_gib": r.deck_size * instance_bytes / 2**30,
        "variant": r.variant,
        "iterations": r.iterations,
        "mean_ms": float(np.mean(r.times_ms)) if r.times_ms else None,
        "std_ms": float(np.std(r.times_ms)) if r.times_ms else None,
        "num_runs": len(r.times_ms or []),
        "error": f"{type(r.error).__name__}: {r.error}".splitlines()[0] if r.error else None,
    }
    for r in results
])

# Query specs of the machine used during the experiment
_cc_major, _cc_minor = torch.cuda.get_device_capability(params.cuda_device_id)
_cuda_memory_bytes = torch.cuda.get_device_properties(params.cuda_device_id).total_memory
_host_memory_bytes = get_total_host_bytes()
_cuda_limit_bytes = resolve_memory_limit(params.cuda_memory_limit, _cuda_memory_bytes)
_host_limit_bytes = resolve_memory_limit(params.host_memory_limit, _host_memory_bytes)

# Put together the report
report = TimePerDeckSizeReport(
    params=params._replace(
        povs_options_per_deck_size={r.deck_size: r.options for r in results if r.variant == "povs_cuda" and r.options}
    ),
    timings=timings,
    plot=plot_time_per_deck_size(
        timings=timings,
        subtitle=f"{params.instance_size} x {params.dtype} instances | {params.iterations} POV iterations | "
        f"{torch.cuda.get_device_name(params.cuda_device_id)}",
        instance_bytes=instance_bytes,
        memory_limits_bytes={
            "GPU memory" if _cuda_limit_bytes == _cuda_memory_bytes else "GPU memory limit": _cuda_limit_bytes,
            "RAM" if _host_limit_bytes == _host_memory_bytes else "RAM limit": _host_limit_bytes,
        },
    ),
    memmap_options_per_deck_size={r.deck_size: r.options for r in results if r.variant == "povs_memmap" and r.options},
    errors={
        variant: errors
        for variant in params.variants
        if (errors := {r.deck_size: r.error for r in results if r.variant == variant and r.error})
    },
    cuda_device_name=torch.cuda.get_device_name(params.cuda_device_id),
    cuda_compute_capability=_cc_major + _cc_minor / 10,
    cuda_memory_gib=_cuda_memory_bytes / 2**30,
    host_memory_gib=_host_memory_bytes / 2**30,
    cuda_memory_limit_gib=_cuda_limit_bytes / 2**30,
    host_memory_limit_gib=_host_limit_bytes / 2**30,
)

# Save the report
path = Path("./data") / Path(__file__).stem / start_time.strftime("%Y-%m-%dT%H:%M:%S")
save_time_per_deck_size_report(report=report, path=path)
print(timings.assign(error=timings["error"].str.slice(0, 90)).to_string(na_rep=""))
print(f"Report saved to {path}")
