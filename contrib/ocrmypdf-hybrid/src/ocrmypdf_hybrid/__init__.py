"""Hybrid OCR engine for OCRmyPDF.

One engine finds and reads the text lines (RapidOCR, or for Japanese
YomiToku or NDLOCR); others cross-check them (NDLOCR, Sarashina), and lines
in doubt are read again (LightOnOCR-3, or a vision model in Ollama).

    ocrmypdf --ocr-engine hybrid -l jpn --hybrid-detector yomitoku --hybrid-backend none in.pdf out.pdf
    ocrmypdf --ocr-engine hybrid --hybrid-model lfm3-vl:latest in.pdf out.pdf
"""
