ARG BASE=ocrmypdf-hybrid/base
FROM ${BASE}

# OpenCV's shared libraries
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# The version tategaki-ocr uses; torch comes from the base image
RUN pip install yomitoku==0.16.3
