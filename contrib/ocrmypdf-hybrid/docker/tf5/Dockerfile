# transformers 5.x on the CUDA 13 base (torch 2.15), for newer architectures: LightOnOCR-3,
# OvisOCR3 (Qwen3.5), PaddleOCR-VL-1.6.
ARG BASE=ocrmypdf-hybrid/base-cu13
FROM ${BASE}

# The versions tategaki-ocr's env runs LightOnOCR-3 and OvisOCR3 with
RUN pip install transformers==5.24.1 huggingface_hub==2.4.0 accelerate \
        sentencepiece protobuf einops
