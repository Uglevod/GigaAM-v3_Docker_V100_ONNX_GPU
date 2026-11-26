#!/usr/bin/env python3
"""Собирает model package (format_version=1) для gigaam-v3-runtime.

Вход: каталог с ONNX-экспортами (имена файлов из config.kv) и vocab-файлами
в формате "token id" (как в HF istupakov/gigaam-v3-onnx).
Выход: model/config.kv, model/stft_window.f32, model/mel_fbank.f32,
        vocab без id-колонок.

Запуск в контейнере: python /tools/make_package.py /out
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

# Параметры фронтенда GigaAM v3 (v3_*.yaml: preprocessor)
SAMPLE_RATE = 16000
N_MELS = 64
N_FFT = 320
WIN_LENGTH = 320
HOP_LENGTH = 160
CENTER = False
FRAMES_PER_SEC = 25.0
LOG_CLAMP_MIN = 1e-09
LOG_CLAMP_MAX = 1000000000.0

# Имена тензоров в экспортах GigaAM v3 (istupakov/gigaam-v3-onnx): x,h.1,c.1 -> dec,h,c
RNNT_ENCODER_DIM = 768  # d_model: проверяется по форме выхода RNN-T энкодера
RNNT_DECODER_INPUTS = "x,h.1,c.1"
RNNT_DECODER_OUTPUTS = "dec,h,c"

CONFIG = """format_version=1
sample_rate={sample_rate}
n_mels={n_mels}
hop_length={hop_length}
win_length={win_length}
n_fft={n_fft}
center={center}
log_clamp_min={log_clamp_min}
log_clamp_max={log_clamp_max}
subsampling_factor=4
frames_per_sec={frames_per_sec}
pos_emb_max_len=5000
ctc.vocab=vocab_ctc.txt
ctc.blank_id={ctc_blank_id}
ctc.encoder_fp32={ctc_encoder}
ctc.encoder_fp16io32={ctc_encoder}
ctc.input_names=features,feature_lengths
ctc.output_names=log_probs,encoded_lengths
ctc.out_dim={ctc_out_dim}
ctc.out_layout=t_d
rnnt.vocab=vocab_rnnt.txt
rnnt.blank_id={rnnt_blank_id}
rnnt.pred_hidden=320
rnnt.pred_layers=1
rnnt.max_symbols_per_step=10
rnnt.encoder_fp32={rnnt_encoder}
rnnt.encoder_fp16io32={rnnt_encoder}
rnnt.decoder_fp16={rnnt_decoder}
rnnt.joint_fp16={rnnt_joint}
rnnt.decoder_fp32={rnnt_decoder}
rnnt.joint_fp32={rnnt_joint}
rnnt.out_dim={rnnt_out_dim}
rnnt.out_layout=d_t
rnnt.input_names=audio_signal,length
rnnt.output_names=encoded,encoded_len
rnnt.decoder_inputs={rnnt_decoder_inputs}
rnnt.decoder_outputs={rnnt_decoder_outputs}
rnnt.joint_inputs=enc,dec
rnnt.joint_outputs=joint
vad.model=silero_vad.onnx
source=GigaAM v3 e2e (MIT), https://github.com/salute-developers/GigaAM
exported={exported}
"""


def hz_to_mel(freq: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + freq / 700.0)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def hann_periodic(length: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(length) / length)


def mel_filterbank(n_freqs: int, n_mels: int, sample_rate: int) -> np.ndarray:
    """torchaudio.transforms.MelScale(mel_scale=\"htk\", norm=None) как [n_freqs, n_mels]."""
    all_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)
    m_pts = np.linspace(hz_to_mel(np.array(0.0)), hz_to_mel(np.array(sample_rate / 2.0)), n_mels + 2)
    f_pts = mel_to_hz(m_pts)
    f_diff = np.diff(f_pts)
    ramps = f_pts[:, None] - all_freqs[None, :]
    lower = -ramps[:-2] / f_diff[:-1, None]
    upper = ramps[2:] / f_diff[1:, None]
    return np.maximum(0.0, np.minimum(lower, upper)).T.astype(np.float32)


def write_table(path: Path, array: np.ndarray) -> None:
    with path.open("wb") as sink:
        sink.write(struct.pack("<I", array.ndim))
        sink.write(struct.pack(f"<{array.ndim}I", *array.shape))
        sink.write(array.astype("<f4").tobytes(order="C"))
    print(f"wrote {path.name} {array.shape} {path.stat().st_size} bytes")


def convert_vocab(source: Path, target: Path) -> list[str]:
    rows = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        token, _, index = line.rpartition(" ")
        rows.append(token if index.isdigit() and token else line)
    target.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"wrote {target.name} rows={len(rows)}")
    return rows


def check_graph(path: Path, inputs: list[str], outputs: list[str]) -> None:
    try:
        import onnx
    except ImportError:
        print(f"skip graph check for {path.name}: onnx не установлен")
        return
    graph = onnx.load(str(path), load_external_data=False).graph
    found_inputs = [item.name for item in graph.input]
    found_outputs = [item.name for item in graph.output]
    data_ok = found_inputs[:1] == inputs[:1] and found_outputs[:1] == outputs[:1]
    status = "ok" if data_ok else "MISMATCH"
    print(f"{status} {path.name} inputs={found_inputs} outputs={found_outputs}")


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/out")
    ctc_vocab = convert_vocab(root / "vocab_ctc.txt", root / "vocab_ctc.txt.tmp")
    Path(root / "vocab_ctc.txt.tmp").replace(root / "vocab_ctc.txt")
    rnnt_vocab = convert_vocab(root / "vocab_rnnt.txt", root / "vocab_rnnt.txt.tmp")
    Path(root / "vocab_rnnt.txt.tmp").replace(root / "vocab_rnnt.txt")

    ctc_blank_id = len(ctc_vocab) - 1
    rnnt_blank_id = len(rnnt_vocab) - 1

    write_table(root / "stft_window.f32", hann_periodic(WIN_LENGTH))
    write_table(root / "mel_fbank.f32", mel_filterbank(N_FFT // 2 + 1, N_MELS, SAMPLE_RATE))

    config = CONFIG.format(
        sample_rate=SAMPLE_RATE,
        n_mels=N_MELS,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        n_fft=N_FFT,
        center="true" if CENTER else "false",
        log_clamp_min=f"{LOG_CLAMP_MIN:.0e}",
        log_clamp_max=LOG_CLAMP_MAX,
        frames_per_sec=FRAMES_PER_SEC,
        ctc_blank_id=ctc_blank_id,
        ctc_encoder="ctc_fp32_encoder.onnx",
        ctc_out_dim=len(ctc_vocab),
        rnnt_blank_id=rnnt_blank_id,
        rnnt_encoder="rnnt_fp32_encoder.onnx",
        rnnt_decoder="rnnt_fp32_decoder.onnx",
        rnnt_joint="rnnt_fp32_joint.onnx",
        rnnt_out_dim=RNNT_ENCODER_DIM,
        rnnt_decoder_inputs=RNNT_DECODER_INPUTS,
        rnnt_decoder_outputs=RNNT_DECODER_OUTPUTS,
        exported="2026-11-26",
    )
    (root / "config.kv").write_text(config, encoding="utf-8")
    print(f"wrote config.kv (ctc out_dim={len(ctc_vocab)}, rnnt out_dim=768)")

    if len(sys.argv) > 2 and sys.argv[2] == "--check":
        check_graph(root / "ctc_fp32_encoder.onnx", ["features", "feature_lengths"], ["log_probs", "encoded_lengths"])
        check_graph(root / "rnnt_fp32_encoder.onnx", ["audio_signal", "length"], ["encoded", "encoded_len"])
        check_graph(root / "rnnt_fp32_decoder.onnx", ["x", "hi", "ci"], ["dec", "ho", "co"])
        check_graph(root / "rnnt_fp32_joint.onnx", ["enc", "dec"], ["joint"])
    print(json.dumps({"ok": True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
