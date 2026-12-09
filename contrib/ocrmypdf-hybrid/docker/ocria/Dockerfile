# OCRia-1 (llamaindex/OCRia-1-GGUF), served by llama.cpp's llama-server and
# read through the plugin's ocria adapter. The adapter starts llama-server
# inside this container; the worker server only needs Pillow.
#
# The BF16 weights (10.4 GB) leave no room on a 12 GB card; the Q8_0 GGUF
# (5.2 GB, same ParseBench score) does:
#   hf download llamaindex/OCRia-1-GGUF OCRia-1-Q8_0.gguf mmproj-OCRia-1-f16.gguf prompt.txt
ARG LLAMA=ghcr.io/ggml-org/llama.cpp:server-cuda
FROM ${LLAMA}
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3-pil \
 && rm -rf /var/lib/apt/lists/*
