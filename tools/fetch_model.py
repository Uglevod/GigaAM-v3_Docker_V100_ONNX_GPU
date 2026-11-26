#!/usr/bin/env python3
"""Скачивает ONNX-экспорты GigaAM v3 (HF istupakov/gigaam-v3-onnx, MIT)
и раскладывает их под именами, на которые ссылается model/config.kv.

Запускается внутри контейнера: python:3.11-slim (см. fetch-all.sh).
Повторный запуск докачивает недостающее и пропускает готовое.
"""
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/istupakov/gigaam-v3-onnx/resolve/main/"
FILES = [
    ("v3_e2e_ctc.onnx", "ctc_fp32_encoder.onnx", 885_950_079),
    ("v3_e2e_ctc_vocab.txt", "vocab_ctc.txt", 2_007),
    ("v3_e2e_rnnt_encoder.onnx", "rnnt_fp32_encoder.onnx", 885_084_534),
    ("v3_e2e_rnnt_decoder.onnx", "rnnt_fp32_decoder.onnx", 4_599_910),
    ("v3_e2e_rnnt_joint.onnx", "rnnt_fp32_joint.onnx", 2_712_896),
    ("v3_e2e_rnnt_vocab.txt", "vocab_rnnt.txt", 13_354),
]


def human(value: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f}{unit}"
        value /= 1024
    return f"{value:.1f}GiB"


def fetch(name: str, target: Path, expected: int) -> None:
    exact = not name.endswith(".txt")
    if target.exists() and target.stat().st_size > 0 and (not exact or target.stat().st_size == expected):
        print(f"[skip] {target.name} уже на месте ({human(target.stat().st_size)})", flush=True)
        return
    url = BASE + name
    tmp = target.with_name(target.name + ".part")
    print(f"[get ] {name} -> {target.name} ({human(expected)})", flush=True)
    started = time.monotonic()
    done = 0
    last = 0.0
    with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as sink:
        total = int(response.headers.get("Content-Length") or expected)
        while True:
            chunk = response.read(1 << 22)
            if not chunk:
                break
            sink.write(chunk)
            done += len(chunk)
            now = time.monotonic()
            if now - last > 1.0:
                last = now
                rate = done / max(now - started, 1e-6)
                share = 100.0 * done / total if total else 0.0
                print(f"       {share:5.1f}% {human(done)} / {human(total)} {human(rate)}/s", flush=True)
    tmp.replace(target)
    print(f"[done] {target.name} {human(target.stat().st_size)}", flush=True)


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "/out")
    out.mkdir(parents=True, exist_ok=True)
    for source, target, expected in FILES:
        fetch(source, out / target, expected)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
