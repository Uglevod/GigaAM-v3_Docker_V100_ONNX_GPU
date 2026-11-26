#!/usr/bin/env python3
"""Распаковывает нативные библиотеки ONNX Runtime из wheel в каталог.

python /tools/extract_ort.py /w/onnxruntime_gpu-1.25.1-....whl /w/ort-cuda12
"""
import os
import sys
import zipfile


def main() -> int:
    wheel = sys.argv[1]
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith("onnxruntime/capi/") and os.path.basename(name).startswith("libonnxruntime"):
                data = archive.read(name)
                target = os.path.join(out, os.path.basename(name))
                with open(target, "wb") as sink:
                    sink.write(data)
                print(os.path.basename(name), len(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
