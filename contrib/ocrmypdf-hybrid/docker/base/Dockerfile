# Shared by the engine images: Python, and torch with its CUDA libraries
# (from the wheels: no CUDA toolkit image needed, only the host's driver).
# The engines' own packages go in thin images on top, so torch is stored once.
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # The container runs as the calling user, with the host's Hugging Face
    # cache mounted (read-only when offline): keep everything else it writes
    # in /tmp
    HOME=/tmp \
    HF_MODULES_CACHE=/tmp/hf-modules \
    TORCH_HOME=/tmp/torch \
    XDG_CACHE_HOME=/tmp/cache

# torch 2.9.1 + CUDA 12.8: what Sarashina's transformers 4.57 was tested with,
# and new enough for YomiToku (torch>=2.6)
RUN pip install --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.9.1 torchvision==0.24.1 \
 && pip install pillow numpy
