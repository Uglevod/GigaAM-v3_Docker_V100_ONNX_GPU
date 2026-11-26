#!/usr/bin/env python3
"""Транскрибация аудиофайлов (mp3 и другие форматы сервиса) с сохранением в текст.

Результат пишется рядом с исходником: `track.mp3` -> `track.mp3.txt`
(или `track.txt` с флагом --replace-ext). Только стандартная библиотека:
сервис декодирует mp3/flac/ogg/opus сам, ffmpeg не нужен.

Длинные файлы режутся на части по границам MP3-кадров, чтобы не упираться в
ASR_BODY_LIMIT_MB и ASR_REQ_TIMEOUT_SEC.

Примеры:
    python3 clients/transcribe_file.py audio.mp3
    python3 clients/transcribe_file.py ~/Music/*.mp3 --model rnnt --words
    python3 clients/transcribe_file.py long.mp3 --chunk-sec 300
    python3 clients/transcribe_file.py audio.mp3 --replace-ext --overwrite
"""
import argparse
import json
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

MAX_BODY_BYTES = 64 * 1024 * 1024          # ASR_BODY_LIMIT_MB=64 из compose
SAFE_BODY_BYTES = 60 * 1024 * 1024         # оставляем запас на multipart/фрейминг
DEFAULT_CHUNK_SEC = 600.0                  # 10 минут на запрос

MPEG_VERSIONS = {3: "1", 2: "2", 0: "2.5"}
LAYER3_BITRATES = {
    "1": [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0],
    "2": [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0],
    "2.5": [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0],
}
SAMPLE_RATES = {"1": [44100, 48000, 32000], "2": [22050, 24000, 16000], "2.5": [11025, 12000, 8000]}


def id3_size(data: bytes) -> int:
    if len(data) < 10 or data[:3] != b"ID3":
        return 0
    size = (data[6] & 0x7F) << 21 | (data[7] & 0x7F) << 14 | (data[8] & 0x7F) << 7 | (data[9] & 0x7F)
    return 10 + size + (10 if data[5] & 0x10 else 0)


def mp3_frames(data: bytes) -> list[tuple[int, int, float]]:
    """Список (смещение, длина, длительность_сек) кадров Layer III.

    Битые места (теги, мусор между кадрами) пропускаются поиском следующего
    sync-слова, уже собранные кадры не теряются.
    """
    offset = id3_size(data)
    total = len(data)
    frames: list[tuple[int, int, float]] = []
    while offset + 4 <= total:
        if data[offset] != 0xFF or (data[offset + 1] & 0xE0) != 0xE0:
            offset = resync(data, offset, total)
            if offset < 0:
                break
            continue
        version = MPEG_VERSIONS.get((data[offset + 1] >> 3) & 0x03)
        layer = (data[offset + 1] >> 1) & 0x03
        bitrate = LAYER3_BITRATES[version][(data[offset + 2] >> 4) & 0x0F] if version else 0
        rate = SAMPLE_RATES[version][(data[offset + 2] >> 2) & 0x03] if version else 0
        if version is None or layer != 0x01 or not bitrate or not rate:
            offset = resync(data, offset, total)
            if offset < 0:
                break
            continue
        padding = (data[offset + 2] >> 1) & 0x01
        samples = 1152 if version == "1" else 576
        length = (144 if version == "1" else 72) * bitrate * 1000 // rate + padding
        if length < 4 or offset + length > total:
            break
        frames.append((offset, length, samples / rate))
        offset += length
    return frames


def resync(data: bytes, offset: int, total: int, window: int = 65536) -> int:
    """Ищет следующее sync-слово; -1, если дальше ничего похожего на кадр нет."""
    limit = min(total - 4, offset + window)
    index = offset + 1
    while index < limit:
        if data[index] == 0xFF and (data[index + 1] & 0xE0) == 0xE0:
            return index
        index += 1
    return -1


def plan_chunks(data: bytes, chunk_sec: float) -> list[tuple[int, int, float]] | None:
    """Делит файл на части по границам кадров: (начало, длина, смещение_сек)."""
    frames = mp3_frames(data)
    if not frames:
        return None
    chunks: list[tuple[int, int, float]] = []
    start_index = 0
    timeline = 0.0
    while start_index < len(frames):
        begin = frames[start_index][0]
        elapsed = 0.0
        index = start_index
        while index < len(frames) and elapsed < chunk_sec:
            elapsed += frames[index][2]
            index += 1
        end = frames[index][0] if index < len(frames) else frames[-1][0] + frames[-1][1]
        if end - begin > SAFE_BODY_BYTES:            # страховка: часть всё ещё велика
            index = start_index
            elapsed = 0.0
            while index < len(frames) and frames[index][0] + frames[index][1] - begin < SAFE_BODY_BYTES:
                elapsed += frames[index][2]
                index += 1
            end = frames[index][0] if index < len(frames) else frames[-1][0] + frames[-1][1]
        chunks.append((begin, end - begin, timeline))
        timeline += sum(frame[2] for frame in frames[start_index:index])
        start_index = index
    return chunks


def transcribe(blob: bytes, url: str, model: str, words: bool, ext: str | None) -> dict:
    query = {"model": model}
    if words:
        query["words"] = "true"
    if ext:
        query["ext"] = ext
    target = f"{url.rstrip('/')}/v1/transcribe?{urllib.parse.urlencode(query)}"
    request = urllib.request.Request(target, data=blob, method="POST")
    request.add_header("Content-Type", "application/octet-stream")
    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")
        raise SystemExit(f"HTTP {error.code} ({len(blob)} байт): {detail}")


def output_path(source: Path, replace_ext: bool) -> Path:
    return source.with_suffix(".txt") if replace_ext else source.with_name(source.name + ".txt")


def main() -> int:
    parser = argparse.ArgumentParser(description="mp3/аудио -> текст, рядом с файлом")
    parser.add_argument("files", nargs="+", type=Path, help="аудиофайлы")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", choices=("ctc", "rnnt"), default="ctc")
    parser.add_argument("--words", action="store_true", help="добавить слова с таймингами")
    parser.add_argument("--chunk-sec", type=float, default=DEFAULT_CHUNK_SEC,
                        help="длина части при нарезке длинного mp3")
    parser.add_argument("--max-chunks", type=int, help="ограничить число частей (для проверки)")
    parser.add_argument("--replace-ext", action="store_true", help="track.txt вместо track.mp3.txt")
    parser.add_argument("--overwrite", action="store_true", help="перезаписывать готовый .txt")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    failures = 0
    for source in args.files:
        if not source.exists():
            print(f"[skip] нет файла {source}", file=sys.stderr)
            failures += 1
            continue
        target = output_path(source, args.replace_ext)
        if target.exists() and not args.overwrite:
            print(f"[skip] {target} уже есть (--overwrite чтобы перезаписать)", file=sys.stderr)
            continue

        data = source.read_bytes()
        single = len(data) <= SAFE_BODY_BYTES
        chunks = None if single else plan_chunks(data, args.chunk_sec)
        if chunks is None and not single:
            print(f"[warn] {source.name}: не удалось нарезать mp3 ({len(data)} байт > лимита) — "
                  f"отправляю целиком, возможен 413", file=sys.stderr)
            chunks = [(0, len(data), 0.0)]
        if single:
            chunks = [(0, len(data), 0.0)]
        if args.max_chunks:
            chunks = chunks[: args.max_chunks]

        pieces: list[str] = []
        timeline: list[dict] = []
        total_rtf = 0.0
        started = time.monotonic()
        for number, (offset, length, start_sec) in enumerate(chunks, start=1):
            blob = data[offset:offset + length]
            print(f"[{number}/{len(chunks)}] {source.name}: {length / 1048576:.1f} МиБ, "
                  f"с {start_sec / 60:.1f} мин", file=sys.stderr)
            result = transcribe(blob, args.url, args.model, args.words, source.suffix.lstrip(".") or None)
            pieces.append((result.get("text") or "").strip())
            total_rtf += float(result.get("rtf", 0.0))
            for word in result.get("words") or []:
                timeline.append({
                    "start": round(float(word.get("start", 0.0)) + start_sec, 2),
                    "end": round(float(word.get("end", 0.0)) + start_sec, 2),
                    "text": word.get("text", ""),
                })

        text = "\n".join(piece for piece in pieces if piece)
        body = text + "\n"
        if args.words and timeline:
            body += "\n" + "\n".join(f"{word['start']:>8.2f} {word['end']:>8.2f}  {word['text']}" for word in timeline) + "\n"
        target.write_text(body, encoding="utf-8")

        if not args.quiet:
            print(f"[ok] {target}: {len(text)} символов, частей {len(chunks)}, "
                  f"{time.monotonic() - started:.1f} с, rtf≈{total_rtf / len(chunks):.3f}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
