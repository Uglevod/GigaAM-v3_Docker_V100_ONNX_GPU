#!/usr/bin/env bash
# Скачивает и собирает всё, что нужно для запуска GigaAM v3 ASR на GPU.
# На хост ничего не устанавливается: только docker pull/run/build.
# Повторный запуск безопасен: готовые образы и файлы пропускаются.
set -euo pipefail
cd "$(dirname "$0")"

MODEL_DIR="$(realpath -m "${ASR_MODEL_DIR:-./model}")"
VENDOR_DIR="$(realpath -m ./vendor)"
PYTHON_IMAGE="python:3.11-slim"
CUDA12_IMAGE="nvidia/cuda:12.9.1-cudnn-runtime-ubuntu24.04"
ORT_VERSION="1.25.1"          # последняя сборка ONNX Runtime GPU под CUDA 12
ORT_WHEEL="onnxruntime_gpu-${ORT_VERSION}-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"

step() { printf '\n=== %s\n' "$*"; }

step "Проверка docker и nvidia runtime"
docker version --format 'docker {{.Server.Version}}'
docker info -f 'runtimes: {{range $k,$v := .Runtimes}}{{$k}} {{end}}'

step "Базовый образ ${CUDA12_IMAGE} (~3.1 ГБ сжатого)"
docker pull "$CUDA12_IMAGE"

step "Образ ${PYTHON_IMAGE} (скачивание, упаковка модели, распаковка ORT, ~120 МБ)"
docker pull "$PYTHON_IMAGE"

step "Модель GigaAM v3 e2e ONNX (~1.8 ГБ) -> ${MODEL_DIR}"
mkdir -p "$MODEL_DIR"
docker run --rm \
  -v "$PWD/tools:/tools:ro" \
  -v "$MODEL_DIR:/out" \
  "$PYTHON_IMAGE" python /tools/fetch_model.py /out

step "Сборка model package: config.kv, stft_window.f32, mel_fbank.f32, vocab"
docker run --rm \
  -v "$PWD/tools:/tools:ro" \
  -v "$MODEL_DIR:/out" \
  "$PYTHON_IMAGE" \
  sh -c 'pip install --quiet numpy onnx && python /tools/make_package.py /out --check'

step "ONNX Runtime ${ORT_VERSION} (CUDA 12) из PyPI -> vendor/ort-cuda12"
mkdir -p "$VENDOR_DIR"
if compgen -G "$VENDOR_DIR/ort-cuda12/libonnxruntime.so.*" >/dev/null; then
  echo "[skip] vendor/ort-cuda12 уже распакован"
else
  docker run --rm \
    -v "$PWD/tools:/tools:ro" \
    -v "$VENDOR_DIR:/w" \
    "$PYTHON_IMAGE" \
    sh -c "pip download onnxruntime-gpu==${ORT_VERSION} --no-deps -d /w >/dev/null 2>&1 \
           && python /tools/extract_ort.py /w/${ORT_WHEEL} /w/ort-cuda12"
fi

step "Сборка образа gigaam-asr:cuda12 (CUDA 12.9 + ORT CUDA 12)"
docker build -f Dockerfile.cuda12 -t gigaam-asr:cuda12 .

step "Итог"
du -sh "$MODEL_DIR" 2>/dev/null || true
docker images --format '{{.Repository}}:{{.Tag}} {{.Size}}' | grep -E 'gigaam-asr|nvidia/cuda:12' || true
printf '\nДальше: docker compose up -d (карта в .env: GPU_DEVICE=1 -> Tesla V100, 0 -> RTX 3060)\n'
