import os

from dotenv import load_dotenv

load_dotenv()

# Configure allocators before submodules import PyTorch or initialize Ray.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
os.environ.setdefault("RAY_memory_usage_threshold", "0.98")
