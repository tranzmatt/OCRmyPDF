# transformers 4.x on the shared base, for models published against it:
# Sarashina2.2-OCR, MinerU2.5-Pro, TeleOCR (all pin 4.57.x in their cards).
ARG BASE=ocrmypdf-hybrid/base
FROM ${BASE}

# huggingface_hub>=1.0 rejects Sarashina's published vision config
RUN pip install transformers==4.57.1 "huggingface_hub<1.0" accelerate \
        sentencepiece protobuf
