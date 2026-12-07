# Sarashina2.2-OCR, loaded by tategaki-ocr's SarashinaOCRRunner. Build with
# tategaki-ocr's source as a named context (see ../build.sh):
#   docker build --build-context tategaki=/path/to/tategaki-ocr ...
ARG BASE=ocrmypdf-hybrid/tf4
FROM ${BASE}

# tategaki_ocr imports nothing at package level, so it installs on its own
COPY --from=tategaki pyproject.toml README.md /opt/tategaki-ocr/
COPY --from=tategaki src /opt/tategaki-ocr/src
RUN pip install --no-deps /opt/tategaki-ocr
