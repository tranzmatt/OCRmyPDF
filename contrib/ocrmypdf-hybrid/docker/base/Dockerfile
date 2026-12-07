# Shared by the engine images: Python, and torch with its CUDA libraries
# (from the wheels: no CUDA toolkit image needed, only the host's driver).
# The engines' own packages go in thin images on top, so torch is stored once.
#
# torch 2.15 with CUDA 13.2: OvisOCR3 reads a page 2.4x faster on it than on
# 2.9.1 (CUDA 12.8), and Sarashina, YomiToku, MinerU and TeleOCR read the
# same text on both. For a CUDA 12 build, if a model ever needs one:
#   --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128 \
#   --build-arg TORCH=2.9.1 --build-arg TORCHVISION=0.24.1
FROM python:3.12-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu132
ARG TORCH=2.15.0
ARG TORCHVISION=0.29.2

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

RUN pip install --index-url "$TORCH_INDEX" \
        torch=="$TORCH" torchvision=="$TORCHVISION" \
 && pip install pillow numpy
