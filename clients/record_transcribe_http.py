#!/usr/bin/env python3
"""Запись с микрофона и транскрипция через HTTP POST /v1/transcribe.

Только стандартная библиотека. Запись выполняет внешний рекордер
(parecord / pw-record / arecord), скрипт его запускает и останавливает.

Примеры:
    python3 clients/record_transcribe_http.py                    # 6 с с микрофона по умолчанию
    python3 clients/record_transcribe_http.py --seconds 10
    python3 clients/record_transcribe_http.py --list             # список источников
    python3 clients/record_transcribe_http.py --device alsa_input.usb-...mono-fallback
    python3 clients/record_transcribe_http.py --file audio.wav --model rnnt
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

RATE = 16000
CHANNELS = 1


def pick_recorder() -> str:
    for tool in ("parecord", "pw-record", "arecord"):
        if shutil.which(tool):
            return tool
    raise SystemExit("не найден ни parecord, ни pw-record, ни arecord")


def recorder_argv(tool: str, device: str | None, seconds: float, target: Path) -> list[str]:
    if tool == "parecord":
        return [
            "parecord",
            "--file-format=wav",
            f"--rate={RATE}",
            f"--channels={CHANNELS}",
            "--format=s16le",
            f"--device={device or '@DEFAULT_SOURCE@'}",
            str(target),
        ]
    if tool == "pw-record":
        argv = ["pw-record", f"--rate={RATE}", f"--channels={CHANNELS}", "--format=s16", "--media-category=Capture"]
        if device:
            argv += ["--target", device]
        return argv + [str(target)]
    return [
        "arecord", "-q", "-D", device or "default",
        "-f", "S16_LE", "-r", str(RATE), "-c", str(CHANNELS),
        "-t", "wav", "-d", str(max(1, int(seconds))), str(target),
    ]


def list_devices() -> None:
    tool = pick_recorder()
    if tool == "arecord":
        subprocess.run(["arecord", "-l"], check=False)
    elif shutil.which("pactl"):
        subprocess.run(["pactl", "list", "short", "sources"], check=False)
    else:
        subprocess.run(["pw-record", "--list-targets"], check=False)


def record(seconds: float, device: str | None, target: Path) -> Path:
    tool = pick_recorder()
    argv = recorder_argv(tool, device, seconds, target)
    print(f"[rec] {tool}, {seconds:.1f} с, источник: {device or 'по умолчанию'}", file=sys.stderr)
    if tool == "arecord":
        subprocess.run(argv, check=True)
    else:
        process = subprocess.Popen(argv)
        try:
            time.sleep(seconds)
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
    if not target.exists() or target.stat().st_size < 1000:
        raise SystemExit("запись пустая: проверь микрофон и источник (--list)")
    return target


def transcribe(path: Path, base_url: str, model: str, words: bool) -> dict:
    query = urllib.parse.urlencode({"model": model, "words": "true" if words else "false"})
    url = f"{base_url.rstrip('/')}/v1/transcribe?{query}"
    body = path.read_bytes()
    print(f"[http] POST {url} ({len(body)} байт)", file=sys.stderr)
    request = urllib.request.Request(url, data=body, method="POST")
    request.add_header("Content-Type", "application/octet-stream")
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise SystemExit(f"HTTP {error.code}: {error.read().decode('utf-8', 'replace')}")
    payload["_wall_sec"] = round(time.monotonic() - started, 3)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Микрофон -> POST /v1/transcribe")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--device", help="источник записи (см. --list)")
    parser.add_argument("--list", action="store_true", help="показать источники и выйти")
    parser.add_argument("--file", type=Path, help="не записывать, взять готовый файл")
    parser.add_argument("--model", choices=("ctc", "rnnt"), default="ctc")
    parser.add_argument("--words", action="store_true", help="слова с таймингами")
    parser.add_argument("--save", type=Path, help="сохранить запись по этому пути")
    args = parser.parse_args()

    if args.list:
        list_devices()
        return 0

    temporary = None
    if args.file:
        audio = args.file
        if not audio.exists():
            raise SystemExit(f"нет файла {audio}")
    else:
        handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        handle.close()
        temporary = Path(handle.name)
        audio = record(args.seconds, args.device, temporary)
        if args.save:
            shutil.copyfile(audio, args.save)
            print(f"[rec] сохранено в {args.save}", file=sys.stderr)

    try:
        result = transcribe(audio, args.url, args.model, args.words)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\n=== {result.get('model')}: {result.get('text', '')}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
