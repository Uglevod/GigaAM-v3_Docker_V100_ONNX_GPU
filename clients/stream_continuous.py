#!/usr/bin/env python3
"""Непрерывное потоковое распознавание с микрофона: текст печатается по мере
готовности, работа идёт до Ctrl-C.

Отличие от record_stream_ws.py: там запись фиксированной длины, здесь микрофон
читается непрерывно, аудио уходит в WebSocket кусками по 100 мс, а окончательно
распознанные слова сразу выводятся в stdout.

Примеры:
    python3 clients/stream_continuous.py                     # до Ctrl-C
    python3 clients/stream_continuous.py --tail              # ещё и нестабильный хвост
    python3 clients/stream_continuous.py --list              # источники записи
    python3 clients/stream_continuous.py --device alsa_input.usb-...mono-fallback
    python3 clients/stream_continuous.py --file audio.wav    # проверка без микрофона
"""
import argparse
import json
import select
import shutil
import socket
import subprocess
import sys
import time
import urllib.parse
import wave
from pathlib import Path

from record_stream_ws import WebSocket, list_devices, pick_recorder

RATE = 16000
CHANNELS = 1
CHUNK_MS = 100
NO_SPACE_BEFORE = set(".,!?:;)]}»…")
NO_SPACE_AFTER = set("([{«")


def join(parts: list[str]) -> str:
    text: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if text and part[0] not in NO_SPACE_BEFORE and text[-1][-1] not in NO_SPACE_AFTER:
            text.append(" ")
        text.append(part)
    return "".join(text)


def recorder_stdout_argv(tool: str, device: str | None) -> list[str]:
    if tool == "parecord":
        return [
            "parecord", "--raw", f"--rate={RATE}", f"--channels={CHANNELS}",
            "--format=s16le", f"--device={device or '@DEFAULT_SOURCE@'}",
        ]
    if tool == "pw-record":
        argv = ["pw-record", f"--rate={RATE}", f"--channels={CHANNELS}", "--format=s16", "--media-category=Capture"]
        if device:
            argv += ["--target", device]
        return argv + ["-"]
    return [
        "arecord", "-q", "-D", device or "default", "-f", "S16_LE",
        "-r", str(RATE), "-c", str(CHANNELS), "-t", "raw",
    ]


class Transcript:
    """Держит ревизии слов и печатает только те, что уже помечены stable."""

    def __init__(self, show_tail: bool) -> None:
        self.words: list[dict] = []
        self.printed = 0
        self.show_tail = show_tail
        self.closed_line = True

    def feed(self, message: str, verbose: bool) -> str | None:
        event = json.loads(message)
        kind = event.get("type")
        if verbose:
            print(f"[ws] {message}", file=sys.stderr)
        if kind == "words":
            revise_from = int(event.get("revise_from", 0) or 0)
            self.words = self.words[:revise_from] + event.get("words", [])
            self.emit_stable()
            self.show_unstable()
        elif kind == "final":
            self.emit_stable()
            self.show_unstable(force_clear=True)
        elif kind == "error":
            print(f"\n[ws] ошибка: {event.get('message')}", file=sys.stderr)
        return kind

    def stable_prefix(self) -> int:
        count = 0
        for word in self.words:
            if not word.get("stable"):
                break
            count += 1
        return count

    def emit_stable(self) -> None:
        upto = self.stable_prefix()
        if upto > self.printed:
            fresh = [word.get("text", "") for word in self.words[self.printed:upto]]
            if not self.closed_line:
                print("\r" + " " * 78 + "\r", end="", file=sys.stderr)
                self.closed_line = True
            print(join(fresh), flush=True)
            self.printed = upto

    def show_unstable(self, force_clear: bool = False) -> None:
        if not self.show_tail:
            return
        tail = join([word.get("text", "") for word in self.words[self.printed:]])
        if tail:
            print(f"\r… {tail:<74}", end="", file=sys.stderr, flush=True)
            self.closed_line = False
        elif force_clear and not self.closed_line:
            print("\r" + " " * 78 + "\r", end="", file=sys.stderr, flush=True)
            self.closed_line = True

    def finish(self) -> str:
        rest = join([word.get("text", "") for word in self.words[self.printed:]])
        if rest:
            self.show_unstable(force_clear=True)
            print(rest, flush=True)
            self.printed = len(self.words)
        return join([word.get("text", "") for word in self.words])


def drain(socket_client: WebSocket, transcript: Transcript, verbose: bool) -> bool:
    """Разбирает все уже пришедшие события. False — соединение закрыто."""
    while True:
        try:
            ready = select.select([socket_client.socket], [], [], 0)[0]
        except (OSError, ValueError):
            return False
        if not ready:
            return True
        try:
            message = socket_client.recv_text()
        except socket.timeout:
            return True
        except (EOFError, OSError):
            return False
        if message is None:
            return False
        if transcript.feed(message, verbose) == "end":
            return False


def stream_file(path: Path, socket_client: WebSocket, transcript: Transcript, verbose: bool) -> None:
    with wave.open(str(path), "rb") as source:
        if source.getsampwidth() != 2:
            raise SystemExit("нужен WAV PCM16")
        rate, channels = source.getframerate(), source.getnchannels()
        frames = source.readframes(source.getnframes())
    step = max(2 * channels, int(rate * CHUNK_MS / 1000) * 2 * channels)
    for offset in range(0, len(frames), step):
        socket_client.send_binary(frames[offset:offset + step])
        time.sleep(CHUNK_MS / 1000.0)
        drain(socket_client, transcript, verbose)


def stream_microphone(socket_client: WebSocket, transcript: Transcript, device: str | None, verbose: bool) -> None:
    tool = pick_recorder()
    argv = recorder_stdout_argv(tool, device)
    print(f"[rec] {tool}, непрерывно, источник: {device or 'по умолчанию'} (Ctrl-C — стоп)", file=sys.stderr)
    process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    block = int(RATE * CHUNK_MS / 1000) * 2 * CHANNELS
    try:
        assert process.stdout is not None
        while True:
            data = process.stdout.read(block)
            if not data:
                print("\n[rec] рекордер закончил отдавать данные", file=sys.stderr)
                return
            socket_client.send_binary(data)
            if not drain(socket_client, transcript, verbose):
                return
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description="Непрерывный микрофон -> WS /v1/stream, до Ctrl-C")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--device", help="источник записи (см. --list)")
    parser.add_argument("--list", action="store_true", help="показать источники и выйти")
    parser.add_argument("--file", type=Path, help="стримить файл вместо микрофона (для проверки)")
    parser.add_argument("--emit", choices=("turns", "words", "both"), default="words")
    parser.add_argument("--silence-ms", type=int, default=1200, help="сколько тишины закрывает фразу")
    parser.add_argument("--no-speech-ms", type=int, default=2400)
    parser.add_argument("--tail", action="store_true", help="показывать нестабильный хвост гипотезы")
    parser.add_argument("--verbose", action="store_true", help="печатать все события сервера")
    args = parser.parse_args()

    if args.list:
        list_devices()
        return 0

    parsed = urllib.parse.urlparse(args.url)
    host, port = parsed.hostname or "127.0.0.1", parsed.port or 8080
    rate, channels = RATE, CHANNELS
    if args.file:
        if not args.file.exists():
            raise SystemExit(f"нет файла {args.file}")
        with wave.open(str(args.file), "rb") as source:
            rate, channels = source.getframerate(), source.getnchannels()
    params = {
        "model": "ctc",
        "rate": str(rate),
        "fmt": "pcm16",
        "channels": str(channels),
        "emit": args.emit,
        "silence_ms": str(args.silence_ms),
        "no_speech_ms": str(args.no_speech_ms),
    }
    target = "/v1/stream?" + urllib.parse.urlencode(params)
    print(f"[ws] ws://{host}:{port}{target}", file=sys.stderr)

    transcript = Transcript(args.tail)
    socket_client = WebSocket(host, port, target, timeout=30.0)
    socket_client.socket.settimeout(1.0)
    started = time.monotonic()
    interrupted = False
    try:
        if args.file:
            stream_file(args.file, socket_client, transcript, args.verbose)
        else:
            stream_microphone(socket_client, transcript, args.device, args.verbose)
    except KeyboardInterrupt:
        interrupted = True
        print("\n[ws] Ctrl-C: закрываю поток и дописываю финал", file=sys.stderr)
    finally:
        try:
            socket_client.send_text(json.dumps({"type": "end"}))
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                message = socket_client.recv_text()
                if message is None:
                    break
                if transcript.feed(message, args.verbose) == "end":
                    break
        except (EOFError, OSError, socket.timeout):
            pass
        finally:
            socket_client.close()

    text = transcript.finish()
    print(f"[ws] {time.monotonic() - started:.1f} с, слов {len(transcript.words)}, {'прервано' if interrupted else 'конец файла'}",
          file=sys.stderr)
    print(f"=== {text}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
