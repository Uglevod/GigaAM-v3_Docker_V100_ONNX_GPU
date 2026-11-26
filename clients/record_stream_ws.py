#!/usr/bin/env python3
"""Запись с микрофона и стриминговая транскрипция через WebSocket /v1/stream.

Только стандартная библиотека: WebSocket-клиент реализован вручную
(handshake + маскированные кадры), рекордер внешний (parecord / pw-record / arecord).

Примеры:
    python3 clients/record_stream_ws.py                        # 6 с с микрофона
    python3 clients/record_stream_ws.py --seconds 10 --emit both
    python3 clients/record_stream_ws.py --device alsa_input.usb-...mono-fallback
    python3 clients/record_stream_ws.py --file audio.wav --fast
    python3 clients/record_stream_ws.py --verbose              # печатать все события сервера
"""
import argparse
import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import wave
from pathlib import Path

RATE = 16000
CHANNELS = 1
CHUNK_MS = 100


def pick_recorder() -> str:
    for tool in ("parecord", "pw-record", "arecord"):
        if shutil.which(tool):
            return tool
    raise SystemExit("не найден ни parecord, ни pw-record, ни arecord")


def recorder_argv(tool: str, device: str | None, seconds: float, target: Path) -> list[str]:
    if tool == "parecord":
        return [
            "parecord", "--file-format=wav", f"--rate={RATE}", f"--channels={CHANNELS}",
            "--format=s16le", f"--device={device or '@DEFAULT_SOURCE@'}", str(target),
        ]
    if tool == "pw-record":
        argv = ["pw-record", f"--rate={RATE}", f"--channels={CHANNELS}", "--format=s16", "--media-category=Capture"]
        if device:
            argv += ["--target", device]
        return argv + [str(target)]
    return [
        "arecord", "-q", "-D", device or "default", "-f", "S16_LE",
        "-r", str(RATE), "-c", str(CHANNELS), "-t", "wav", "-d", str(max(1, int(seconds))), str(target),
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


class WebSocket:
    """Минимальный клиент: RFC 6455, text/binary/close/ping."""

    def __init__(self, host: str, port: int, target: str, timeout: float = 30.0) -> None:
        self.socket = socket.create_connection((host, port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        handshake = (
            f"GET {target} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.socket.sendall(handshake.encode())
        header = b""
        while b"\r\n\r\n" not in header:
            piece = self.socket.recv(4096)
            if not piece:
                raise SystemExit("соединение закрыто до завершения handshake")
            header += piece
        head, _, rest = header.partition(b"\r\n\r\n")
        status = head.split(b"\r\n", 1)[0].decode("utf-8", "replace")
        if " 101 " not in status:
            raise SystemExit(f"WebSocket upgrade отклонён: {status} {rest.decode('utf-8', 'replace')}")
        self.buffer = rest

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        header = bytearray([0x80 | opcode])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header += struct.pack(">H", length)
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", length)
        mask = os.urandom(4)
        header += mask
        masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
        self.socket.sendall(bytes(header) + masked)

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode())

    def send_binary(self, payload: bytes) -> None:
        self._send_frame(0x2, payload)

    def _read(self, count: int) -> bytes:
        while len(self.buffer) < count:
            piece = self.socket.recv(max(4096, count - len(self.buffer)))
            if not piece:
                raise EOFError
            self.buffer += piece
        data, self.buffer = self.buffer[:count], self.buffer[count:]
        return data

    def recv_text(self) -> str | None:
        """Возвращает текст сообщения, None при закрытии соединения."""
        while True:
            first, second = self._read(2)
            opcode = first & 0x0F
            length = second & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._read(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._read(8))[0]
            masked = bool(second & 0x80)
            mask = self._read(4) if masked else b""
            payload = self._read(length)
            if masked:
                payload = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
            if opcode == 0x8:
                return None
            if opcode == 0x9:
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            if opcode == 0x1:
                return payload.decode("utf-8", "replace")

    def close(self) -> None:
        try:
            self._send_frame(0x8, b"")
        except OSError:
            pass
        self.socket.close()


NO_SPACE_BEFORE = set(".,!?:;)]}»…")
NO_SPACE_AFTER = set("([{«")


def join_words(words: list[dict]) -> str:
    """Слова приходят без пробелов: собираем текст, ставя пробел между словами,
    но не перед знаками препинания и не после открывающих скобок."""
    parts: list[str] = []
    for word in words:
        text = word.get("text", "").strip()
        if not text:
            continue
        if parts and text[0] not in NO_SPACE_BEFORE and parts[-1][-1] not in NO_SPACE_AFTER:
            parts.append(" ")
        parts.append(text)
    return "".join(parts)


def stream(path: Path, args: argparse.Namespace) -> tuple[str, dict]:
    with wave.open(str(path), "rb") as source:
        rate = source.getframerate()
        channels = source.getnchannels()
        width = source.getsampwidth()
        frames = source.readframes(source.getnframes())
    if width != 2:
        raise SystemExit(f"нужен WAV PCM16, а тут {width * 8} бит")
    if channels > 8:
        raise SystemExit(f"каналов {channels}, максимум 8")

    params = {
        "model": "ctc",
        "rate": str(rate),
        "fmt": "pcm16",
        "channels": str(channels),
        "emit": args.emit,
        "applied_config": "true",
    }
    target = "/v1/stream?" + urllib.parse.urlencode(params)
    host, port = args.host, args.port
    print(f"[ws] ws://{host}:{port}{target} ({len(frames)} байт, {rate} Гц, {channels} кан.)", file=sys.stderr)
    socket_client = WebSocket(host, port, target)

    step = max(2 * channels, int(rate * CHUNK_MS / 1000) * 2 * channels)
    words: list[dict] = []
    stable_upto = 0.0
    final_upto = 0.0
    last_line = ""
    started = time.monotonic()

    def handle(message: str) -> bool:
        nonlocal stable_upto, final_upto, last_line, words
        event = json.loads(message)
        kind = event.get("type")
        if args.verbose:
            print(f"[ws] {message}", file=sys.stderr)
        if kind == "words":
            incoming = event.get("words", [])
            revise_from = int(event.get("revise_from", 0) or 0)
            words = words[:revise_from] + incoming
            line = join_words(words)
            if line != last_line:
                last_line = line
                print(f"\r[partial] {line:<60}", end="", file=sys.stderr, flush=True)
        elif kind == "stable":
            stable_upto = float(event.get("upto", stable_upto))
        elif kind == "final":
            final_upto = float(event.get("upto", final_upto))
        elif kind == "turns":
            for turn in event.get("turns", []):
                text = turn.get("text", "").strip()
                if text:
                    print(f"\r[turn {turn.get('channel', 0)} {turn.get('start', 0):.2f}-{turn.get('end', 0):.2f}] {text}",
                          file=sys.stderr)
        return kind != "end"

    try:
        for offset in range(0, len(frames), step):
            socket_client.send_binary(frames[offset:offset + step])
            if not args.fast:
                time.sleep(CHUNK_MS / 1000.0)
        socket_client.send_text(json.dumps({"type": "end"}))
        while True:
            message = socket_client.recv_text()
            if message is None:
                break
            if not handle(message):
                break
    finally:
        socket_client.close()

    print(file=sys.stderr)
    summary = {
        "words": len(words),
        "stable_upto": round(stable_upto, 2),
        "final_upto": round(final_upto, 2),
        "wall_sec": round(time.monotonic() - started, 2),
    }
    return join_words(words), summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Микрофон -> WS /v1/stream")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="база, ws:// получается из неё")
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--device", help="источник записи (см. --list)")
    parser.add_argument("--list", action="store_true", help="показать источники и выйти")
    parser.add_argument("--file", type=Path, help="не записывать, взять готовый WAV PCM16")
    parser.add_argument("--emit", choices=("turns", "words", "both"), default="words")
    parser.add_argument("--fast", action="store_true", help="не ждать реального времени")
    parser.add_argument("--verbose", action="store_true", help="печатать все события")
    parser.add_argument("--save", type=Path, help="сохранить запись по этому пути")
    args = parser.parse_args()

    if args.list:
        list_devices()
        return 0

    parsed = urllib.parse.urlparse(args.url)
    args.host = parsed.hostname or "127.0.0.1"
    args.port = parsed.port or 8080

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
        text, summary = stream(audio, args)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    print(json.dumps({"text": text, **summary}, ensure_ascii=False, indent=2))
    print(f"=== stream: {text}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
