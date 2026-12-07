#!/bin/sh
# Build the engine images. Layers, each stored once:
#   base (torch 2.9.1, CUDA 12.8) -> tf4, yomitoku -> engines
#   base-cu13 (torch 2.15, CUDA 13.2) -> tf5 -> engines
#   TATEGAKI_OCR=/path/to/tategaki-ocr sh build.sh [yomitoku] [sarashina] [lightonocr] [paddleocr-vl]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
tategaki=${TATEGAKI_OCR:-$HOME/Code/MachineLearning/Nihongo/tategaki-ocr}
engines=${*:-yomitoku sarashina lightonocr paddleocr-vl mineru teleocr ovisocr}

docker build -t ocrmypdf-hybrid/base "$here/base"
docker build -t ocrmypdf-hybrid/base-cu13 \
    --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu132 \
    --build-arg TORCH=2.15.0 --build-arg TORCHVISION=0.29.2 "$here/base"
docker build -t ocrmypdf-hybrid/tf4 "$here/tf4"
docker build -t ocrmypdf-hybrid/tf5 "$here/tf5"
for e in $engines; do
    case $e in
        sarashina) docker build -t ocrmypdf-hybrid/sarashina \
                       --build-context tategaki="$tategaki" "$here/sarashina" ;;
        *)         docker build -t "ocrmypdf-hybrid/$e" "$here/$e" ;;
    esac
done
docker images 'ocrmypdf-hybrid/*'
