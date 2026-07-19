"""Local runtime configuration shared by training, tuning and inference."""

import gc
import os

# These must be set before CUDA and Ray are initialized.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
os.environ.setdefault("RAY_memory_usage_threshold", "0.98")

import ray  # noqa: E402
import torch  # noqa: E402

NUM_CPUS = 8
OBJECT_STORE_MEMORY = 1024 * 1024 * 1024
USE_GPU = torch.cuda.is_available()
NUM_GPUS = 1 if USE_GPU else 0
INFERENCE_DEVICE = torch.device("cuda" if USE_GPU else "cpu")

NUM_WORKERS = 1
CPUS_PER_WORKER = 4
GPUS_PER_WORKER = 1 if USE_GPU else 0
NUM_EPOCHS = 6
BATCH_SIZE = 4 if USE_GPU else 2


def initialize_ray():
    """Start a local Ray runtime with the configuration validated in the notebook."""
    if ray.is_initialized():
        ray.shutdown()

    cleanup_memory()
    return ray.init(
        num_cpus=NUM_CPUS,
        num_gpus=NUM_GPUS,
        object_store_memory=OBJECT_STORE_MEMORY,
        ignore_reinit_error=True,
        include_dashboard=False,
        runtime_env={
            "env_vars": {
                "GITHUB_USERNAME": os.environ.get("GITHUB_USERNAME", "SORTIZ"),
                "PYTORCH_CUDA_ALLOC_CONF": os.environ["PYTORCH_CUDA_ALLOC_CONF"],
                "RAY_memory_usage_threshold": os.environ["RAY_memory_usage_threshold"],
            }
        },
    )


def cleanup_memory():
    """Release Python and CUDA caches left by a workload."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def shutdown_ray():
    """Stop Ray and release local process caches."""
    if ray.is_initialized():
        ray.shutdown()
    cleanup_memory()
